import {
  createFallbackColorTile,
  createFallbackDemTile,
  isValidTileY,
  wrapTileX,
  type GeoTransform,
} from '../geo-math';
import { mapCache } from '@/platform/storage/tiles';
import {
  COLOR_CACHE_MAX_ENTRIES,
  DEM_CACHE_MAX_ENTRIES,
  EOX_FALLBACK_IMAGERY_URL,
  ESRI_IMAGERY_URL,
  MAX_CONCURRENT_REQUESTS,
  TERRARIUM_DEM_URL,
  TERRARIUM_ALT_URL,
  TILE_PX,
} from '../world-constants';

export type ColorTileImage = ImageBitmap | HTMLCanvasElement;

const MISSING_CACHE_LIMIT = 1_024;
// A timeout, rate limit or offline blip is indistinguishable from a missing tile here.
// Skip the tile for a while instead of for the rest of the flight.
export const MISSING_RETRY_MS = 30_000;

class LruMap<K, V> {
  private readonly map = new Map<K, V>();
  private readonly maxSize: number;
  private readonly onEvict: ((val: V) => void) | undefined;

  constructor(maxSize: number, onEvict?: (val: V) => void) {
    this.maxSize = maxSize;
    this.onEvict = onEvict;
  }

  get(key: K): V | undefined {
    const val = this.map.get(key);
    if (val !== undefined) {
      this.map.delete(key);
      this.map.set(key, val);
    }
    return val;
  }

  peek(key: K): V | undefined {
    return this.map.get(key);
  }

  set(key: K, val: V): void {
    const prev = this.map.get(key);
    if (prev !== undefined) {
      this.map.delete(key);
      if (prev !== val) {
        this.onEvict?.(prev);
      }
    }
    this.map.set(key, val);
    while (this.map.size > this.maxSize) {
      const oldestKey = this.map.keys().next().value;
      if (oldestKey === undefined) break;
      const oldestVal = this.map.get(oldestKey);
      this.map.delete(oldestKey);
      if (oldestVal !== undefined) {
        this.onEvict?.(oldestVal);
      }
    }
  }

  clear(): void {
    if (this.onEvict) {
      for (const val of this.map.values()) {
        this.onEvict(val);
      }
    }
    this.map.clear();
  }
}

function closeColorTileImage(img: ColorTileImage): void {
  if (typeof ImageBitmap !== 'undefined' && img instanceof ImageBitmap) {
    img.close();
  }
}

function addBoundedKey(missing: Map<string, number>, key: string): void {
  missing.delete(key);
  if (missing.size >= MISSING_CACHE_LIMIT) {
    const oldest = missing.keys().next().value;
    if (oldest !== undefined) missing.delete(oldest);
  }
  missing.set(key, performance.now() + MISSING_RETRY_MS);
}

function isStillMissing(missing: Map<string, number>, key: string): boolean {
  const retryAt = missing.get(key);
  if (retryAt === undefined) return false;
  if (performance.now() < retryAt) return true;
  missing.delete(key);
  return false;
}

export class RealEarthTileLoader {
  private readonly disposeAbort = new AbortController();
  private epochAbort = new AbortController();
  private epoch = 0;

  private readonly demCache = new LruMap<string, Float32Array>(DEM_CACHE_MAX_ENTRIES);
  private readonly colorCache = new LruMap<string, ColorTileImage>(
    COLOR_CACHE_MAX_ENTRIES,
    closeColorTileImage,
  );
  private readonly fallbackElevations = new WeakSet<Float32Array>();
  private readonly fallbackColorImages = new WeakSet<ColorTileImage>();
  private readonly missingDemKeys = new Map<string, number>();
  private readonly missingColorKeys = new Map<string, number>();
  private readonly inFlightDem = new Map<string, Promise<Float32Array | null>>();
  private readonly inFlightColor = new Map<string, Promise<ColorTileImage | null>>();

  private readonly queue: Array<{ run: () => void; cancel: () => void }> = [];
  private activeRequests = 0;
  private disposed = false;

  private readonly demScratchCanvas: HTMLCanvasElement;
  private readonly demScratchCtx: CanvasRenderingContext2D | null;

  private hotDemZ0 = -1;
  private hotDemX0 = -1;
  private hotDemY0 = -1;
  private hotDemTile0: Float32Array | undefined;
  private hotDemZ1 = -1;
  private hotDemX1 = -1;
  private hotDemY1 = -1;
  private hotDemTile1: Float32Array | undefined;

  public realTilesLoaded = 0;
  public failedTiles = 0;

  constructor() {
    this.demScratchCanvas = document.createElement('canvas');
    this.demScratchCanvas.width = TILE_PX;
    this.demScratchCanvas.height = TILE_PX;
    this.demScratchCtx = this.demScratchCanvas.getContext('2d', { willReadFrequently: true });
  }

  private invalidateHotDemRegs(): void {
    this.hotDemZ0 = -1;
    this.hotDemTile0 = undefined;
    this.hotDemZ1 = -1;
    this.hotDemTile1 = undefined;
  }

  getEpoch(): number {
    return this.epoch;
  }

  /**
   * Cancels all in-flight and queued network requests without discarding already-decoded global
   * WGS-84 tiles in LRU or persistent disk cache, enabling instant revisits after teleports.
   */
  resetEpoch(): number {
    this.epoch += 1;
    this.epochAbort.abort();
    this.epochAbort = new AbortController();
    this.clearPendingQueue();
    this.inFlightDem.clear();
    this.inFlightColor.clear();
    return this.epoch;
  }

  async drain(): Promise<void> {
    await Promise.all([...this.inFlightDem.values(), ...this.inFlightColor.values()]);
  }

  isFallbackDem(data: Float32Array): boolean {
    return this.fallbackElevations.has(data);
  }

  isFallbackColor(img: ColorTileImage): boolean {
    return this.fallbackColorImages.has(img);
  }

  isDemMissing(z: number, x: number, y: number): boolean {
    if (!isValidTileY(y, z)) return true;
    return isStillMissing(this.missingDemKeys, `${z}/${wrapTileX(x, z)}/${y}`);
  }

  isColorMissing(z: number, x: number, y: number): boolean {
    if (!isValidTileY(y, z)) return true;
    return isStillMissing(this.missingColorKeys, `${z}/${wrapTileX(x, z)}/${y}`);
  }

  getDemCached(z: number, x: number, y: number): Float32Array | undefined {
    if (!isValidTileY(y, z)) return undefined;
    return this.demCache.get(`${z}/${wrapTileX(x, z)}/${y}`);
  }

  peekDemCached(z: number, x: number, y: number): Float32Array | undefined {
    if (!isValidTileY(y, z)) return undefined;
    const wx = wrapTileX(x, z);
    if (z === this.hotDemZ0 && wx === this.hotDemX0 && y === this.hotDemY0) {
      return this.hotDemTile0;
    }
    if (z === this.hotDemZ1 && wx === this.hotDemX1 && y === this.hotDemY1) {
      return this.hotDemTile1;
    }
    const tile = this.demCache.peek(`${z}/${wx}/${y}`);
    if (tile !== undefined) {
      this.hotDemZ1 = this.hotDemZ0;
      this.hotDemX1 = this.hotDemX0;
      this.hotDemY1 = this.hotDemY0;
      this.hotDemTile1 = this.hotDemTile0;
      this.hotDemZ0 = z;
      this.hotDemX0 = wx;
      this.hotDemY0 = y;
      this.hotDemTile0 = tile;
    }
    return tile;
  }

  getColorCached(z: number, x: number, y: number): ColorTileImage | undefined {
    if (!isValidTileY(y, z)) return undefined;
    return this.colorCache.get(`${z}/${wrapTileX(x, z)}/${y}`);
  }

  peekColorCached(z: number, x: number, y: number): ColorTileImage | undefined {
    if (!isValidTileY(y, z)) return undefined;
    return this.colorCache.peek(`${z}/${wrapTileX(x, z)}/${y}`);
  }

  clearPendingQueue(): void {
    while (this.queue.length > 0) {
      const item = this.queue.shift();
      item?.cancel();
    }
  }

  private schedule<T>(reqEpoch: number, task: () => Promise<T | null>): Promise<T | null> {
    return new Promise<T | null>((resolve) => {
      const run = () => {
        if (this.disposed || reqEpoch !== this.epoch) {
          resolve(null);
          return;
        }
        this.activeRequests++;
        task()
          .then(
            (val) => resolve(val),
            () => resolve(null),
          )
          .finally(() => {
            this.activeRequests--;
            const next = this.queue.shift();
            if (next) next.run();
          });
      };
      const cancel = () => {
        resolve(null);
      };
      if (this.activeRequests < MAX_CONCURRENT_REQUESTS) {
        run();
      } else {
        this.queue.push({ run, cancel });
      }
    });
  }

  private async fetchBlobWithTimeout(
    url: string,
    timeoutMs: number,
    epochSignal: AbortSignal,
  ): Promise<Blob> {
    const reqAbort = new AbortController();
    const onCancel = () => reqAbort.abort();
    this.disposeAbort.signal.addEventListener('abort', onCancel, { once: true });
    epochSignal.addEventListener('abort', onCancel, { once: true });
    const timer = window.setTimeout(() => reqAbort.abort(), timeoutMs);
    try {
      const response = await fetch(url, {
        mode: 'cors',
        credentials: 'omit',
        signal: reqAbort.signal,
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status} for ${url}`);
      }
      const blob = await response.blob();
      if (this.disposed || reqAbort.signal.aborted) {
        throw new Error('Aborted');
      }
      return blob;
    } finally {
      window.clearTimeout(timer);
      this.disposeAbort.signal.removeEventListener('abort', onCancel);
      epochSignal.removeEventListener('abort', onCancel);
    }
  }

  private async decodeBlob(
    blob: Blob,
    premultiplyAlpha: PremultiplyAlpha = 'none',
  ): Promise<ImageBitmap> {
    return await createImageBitmap(blob, {
      imageOrientation: 'from-image',
      premultiplyAlpha,
      colorSpaceConversion: 'none',
    });
  }

  loadDemTile(
    geo: GeoTransform,
    z: number,
    x: number,
    y: number,
    timeoutMs: number,
    allowProceduralFallback = false,
    requireReal = false,
  ): Promise<Float32Array | null> {
    if (!isValidTileY(y, z)) return Promise.resolve(null);
    const wx = wrapTileX(x, z);
    const key = `${z}/${wx}/${y}`;
    const cached = this.demCache.get(key);
    if (cached && !(requireReal && this.isFallbackDem(cached))) return Promise.resolve(cached);
    if (!requireReal && !allowProceduralFallback && isStillMissing(this.missingDemKeys, key))
      return Promise.resolve(null);

    const existing = this.inFlightDem.get(key);
    if (existing) return existing;

    const reqEpoch = this.epoch;
    const epochSignal = this.epochAbort.signal;

    const promise = this.schedule(reqEpoch, async () => {
      try {
        let blob = await mapCache.getBlob('dem', z, wx, y);
        if (!blob) {
          if (this.disposed || reqEpoch !== this.epoch) return null;
          const deadline = performance.now() + timeoutMs;
          try {
            blob = await this.fetchBlobWithTimeout(
              TERRARIUM_DEM_URL(z, wx, y),
              timeoutMs,
              epochSignal,
            );
          } catch (error) {
            // A transient gateway or CORS failure must not pin an invented
            // height tile in the in-memory atlas for the rest of the flight.
            if (this.disposed || reqEpoch !== this.epoch) return null;
            const remaining = deadline - performance.now();
            if (remaining < 200) throw error;
            blob = await this.fetchBlobWithTimeout(
              TERRARIUM_ALT_URL(z, wx, y),
              remaining,
              epochSignal,
            );
          }
          mapCache.putBlob('dem', z, wx, y, blob);
        }
        if (this.disposed || reqEpoch !== this.epoch) return null;

        const bitmap = await this.decodeBlob(blob);
        try {
          if (this.disposed || reqEpoch !== this.epoch) return null;
          const ctx = this.demScratchCtx;
          if (!ctx) throw new Error('Missing 2D scratch context');
          ctx.clearRect(0, 0, TILE_PX, TILE_PX);
          ctx.drawImage(bitmap, 0, 0, TILE_PX, TILE_PX);
          const rgba = ctx.getImageData(0, 0, TILE_PX, TILE_PX).data;
          const heights = new Float32Array(TILE_PX * TILE_PX);
          for (let i = 0, p = 0; i < heights.length; i++, p += 4) {
            const r = rgba[p] ?? 128;
            const g = rgba[p + 1] ?? 0;
            const b = rgba[p + 2] ?? 0;
            heights[i] = r * 256.0 + g + b * (1.0 / 256.0) - 32_768.0;
          }
          this.realTilesLoaded++;
          this.missingDemKeys.delete(key);
          this.demCache.set(key, heights);
          this.invalidateHotDemRegs();
          return heights;
        } finally {
          bitmap.close();
        }
      } catch {
        if (this.disposed || reqEpoch !== this.epoch) return null;
        this.failedTiles++;
        if (allowProceduralFallback && z <= 10) {
          const fallback = createFallbackDemTile(geo, z, x, y);
          this.fallbackElevations.add(fallback);
          this.demCache.set(key, fallback);
          this.invalidateHotDemRegs();
          return fallback;
        }
        if (!allowProceduralFallback) {
          addBoundedKey(this.missingDemKeys, key);
        }
        return null;
      }
    }).finally(() => {
      if (this.inFlightDem.get(key) === promise) {
        this.inFlightDem.delete(key);
      }
    });

    this.inFlightDem.set(key, promise);
    return promise;
  }

  loadColorTile(
    geo: GeoTransform,
    z: number,
    x: number,
    y: number,
    timeoutMs: number,
    allowProceduralFallback = false,
    requireReal = false,
  ): Promise<ColorTileImage | null> {
    if (!isValidTileY(y, z)) return Promise.resolve(null);
    const wx = wrapTileX(x, z);
    const key = `${z}/${wx}/${y}`;
    const cached = this.colorCache.get(key);
    if (cached && !(requireReal && this.isFallbackColor(cached))) return Promise.resolve(cached);
    if (!requireReal && !allowProceduralFallback && isStillMissing(this.missingColorKeys, key))
      return Promise.resolve(null);

    const existing = this.inFlightColor.get(key);
    if (existing) return existing;

    const reqEpoch = this.epoch;
    const epochSignal = this.epochAbort.signal;

    const promise = this.schedule(reqEpoch, async () => {
      try {
        let blob = await mapCache.getBlob('sat', z, wx, y);
        if (!blob) {
          if (this.disposed || reqEpoch !== this.epoch) return null;
          try {
            blob = await this.fetchBlobWithTimeout(
              ESRI_IMAGERY_URL(z, wx, y),
              timeoutMs,
              epochSignal,
            );
          } catch {
            if (this.disposed || reqEpoch !== this.epoch) return null;
            // Retain real parent imagery when the native high-resolution tile is missing.
            if (z <= 14) {
              blob = await this.fetchBlobWithTimeout(
                EOX_FALLBACK_IMAGERY_URL(z, wx, y),
                timeoutMs,
                epochSignal,
              );
            } else {
              throw new Error(`Z${z} imagery unavailable`);
            }
          }
          mapCache.putBlob('sat', z, wx, y, blob);
        }

        if (this.disposed || reqEpoch !== this.epoch) return null;
        // The colour atlas is an opaque canvas. Decode to its compositing
        // format so the entire tile set need not be converted on each repaint.
        const bitmap = await this.decodeBlob(blob, 'premultiply');
        if (this.disposed || reqEpoch !== this.epoch) {
          bitmap.close();
          return null;
        }
        this.realTilesLoaded++;
        this.missingColorKeys.delete(key);
        this.colorCache.set(key, bitmap);
        return bitmap;
      } catch {
        if (this.disposed || reqEpoch !== this.epoch) return null;
        this.failedTiles++;
        if (!allowProceduralFallback) {
          addBoundedKey(this.missingColorKeys, key);
          return null;
        }
        if (allowProceduralFallback && z <= 10) {
          const fallback = createFallbackColorTile(geo, z, x, y);
          this.fallbackColorImages.add(fallback);
          this.colorCache.set(key, fallback);
          return fallback;
        }
        return null;
      }
    }).finally(() => {
      if (this.inFlightColor.get(key) === promise) {
        this.inFlightColor.delete(key);
      }
    });

    this.inFlightColor.set(key, promise);
    return promise;
  }

  dispose(): void {
    this.disposed = true;
    this.disposeAbort.abort();
    this.epochAbort.abort();
    this.clearPendingQueue();
    this.inFlightDem.clear();
    this.inFlightColor.clear();
    this.demCache.clear();
    this.colorCache.clear();
    this.missingDemKeys.clear();
    this.missingColorKeys.clear();
    this.invalidateHotDemRegs();
    this.demScratchCanvas.width = 1;
    this.demScratchCanvas.height = 1;
  }
}
