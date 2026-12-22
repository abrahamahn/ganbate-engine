// TypeScript declarations for web/sdk: library mode (`createEngine`) and player/self-test
// entry points (`startPlayer`, `startSelfTest`), with which a host page drives the renderer.
// Positions are metres; matrices are 16 numbers, column-major, model to world. Handles
// (textures, meshes, materials, instances, models) are nonzero numbers. Every engine method
// throws an Error carrying the engine's message when a call fails.

export type GanbateApi = 'auto' | 'webgpu' | 'webgl2';
export type GanbateQualityMode = 'realtime' | 'still' | 'hybrid' | 'low-cost';
export type Vec3 = readonly [number, number, number];
export type Rgba = readonly [number, number, number, number?];
export type Matrix4 = ArrayLike<number>;

export interface CreateEngineOptions {
  readonly canvas: HTMLCanvasElement;
  /** Cancels startup preparation; no partially prepared engine is returned. */
  readonly signal?: AbortSignal;
  /** URL, bytes, or pre-instantiated WebAssembly.Instance of ganbate_web.wasm. */
  readonly wasm: string | ArrayBuffer | ArrayBufferView | WebAssembly.Instance;
  /** WebGPU where the browser has it, otherwise WebGL 2 (`auto`, the default). */
  readonly api?: GanbateApi;
  /**
   * How frames reach a WebGPU canvas. 'direct' (the default) draws into the canvas with up to two
   * frames on the GPU. 'settled' draws offscreen and copies each frame to the canvas once the GPU
   * has finished it, with one frame on the GPU, so a refused frame shows the last one again rather
   * than an undrawn buffer's older picture (Safari); it costs throughput.
   */
  readonly present?: 'direct' | 'settled';
  /**
   * WebGPU replays repeated passes from render bundles (the default, but on Apple's WebKit, which
   * refuses some of them); false encodes every pass.
   */
  readonly bundles?: boolean;
  /** A cooked `.gbew` world: URL or bytes. Omit for a scene of props only. */
  readonly world?: string | ArrayBuffer | Uint8Array;
  /**
   * The world's baked ambient occlusion (`ganbate-build bake-ao`): URL or bytes. Loaded instead
   * of baking it live; a missing file, or one baked for another world, leaves the live bake.
   */
  readonly ao?: string | ArrayBuffer | Uint8Array;
  /** A Look file, as an object or JSON text. */
  readonly look?: object | string;
  /** Rendering quality preset (`'realtime' | 'still' | 'hybrid' | 'low-cost'`) or boolean (`true` = `'still'`). */
  readonly quality?: GanbateQualityMode | boolean;
  /** Legacy boolean alias for `quality: 'still'`. */
  readonly still?: boolean;
  /**
   * The tone-map output grades each pixel once, in a pass of its own, rather than five times (the
   * pixel and its four neighbours): the same picture, a fifth of the grading, 32 bytes a pixel more
   * memory traffic. 'auto' asks `gradeOnceFor` (Arm Mali); a device that cannot read 32-bit float
   * textures keeps the fused pass. Default false.
   */
  readonly gradeOnce?: boolean | 'auto';
  /** 0 info, 1 warning, 2 error. */
  readonly onLog?: (level: number, text: string) => void;
  /** Loading phases with progress 0..1. */
  readonly onPhase?: (text: string, progress: number) => void;
}

/** `up` defaults to +Y, `fov` (vertical, degrees) to 50, `shift` (where the target lands, in
 * half-viewports, y up) to none and `near` to 0.08 m. */
export interface GanbateView {
  readonly eye: Vec3;
  readonly target: Vec3;
  readonly up?: Vec3;
  readonly fov?: number;
  readonly shift?: readonly [number, number];
  readonly near?: number;
  /** Depth of field; absent, everything is sharp. */
  readonly focus?: GanbateFocus;
}

/**
 * A lens focused `distance` metres from the eye: nothing nearer blurs, and past it the scene
 * softens, reaching its full blur `depth` metres further on (default 4), `blur` across as a share
 * of the image height (default 0.006, capped at 24 pixels). Overlays stay sharp.
 */
export interface GanbateFocus {
  readonly distance: number;
  readonly depth?: number;
  readonly blur?: number;
}

export type GanbateStereoEyeName = 'mono' | 'left' | 'right';
export type GanbateStereoEye = -1 | 0 | 1;

/** Per-pass GPU times (`setPassTiming`), in milliseconds. */
export interface GanbatePassTiming {
  /** Frames timed. */
  readonly frames: number;
  /** A frame's GPU time: its passes' sum. */
  readonly gpuMs: number;
  /** From a frame's first pass sent to its last finished. */
  readonly wallMs: number;
  /** Each pass by its first pipeline's entry point and size (`fs_restore 1206x1380`). */
  readonly passes: readonly { readonly label: string; readonly ms: number }[];
}

export interface GanbateFrameStats {
  readonly worldDrawsTotal: number;
  readonly worldDrawsSubmitted: number;
  readonly worldDrawsCulled: number;
  readonly shadowStaticCached: boolean;
  readonly shadowWorldDraws: number;
  readonly groundCached: boolean;
  readonly reflectionDrawn: boolean;
  readonly ssaoDrawn: boolean;
  readonly fusedTonemap: boolean;
}

/** What a frame did with the room's cached picture (`GanbateEngine.cacheStats`). */
export interface GanbateCacheStats {
  /** It started from the picture as it was (false: it drew the picture whole). */
  readonly worldCached: boolean;
  /** Regions of the picture emptied and drawn again (props entering or leaving it). */
  readonly regions: number;
  /** Pixels of it that moved props' shadows reach were shaded again. */
  readonly reshaded: boolean;
  /** The water read its lamp light and shadow as kept with the picture (false: computed them). */
  readonly waterKept: boolean;
  /** The water's kept lamp light and shadow were drawn whole. */
  readonly waterStaticsWhole: boolean;
  /** Regions of them drawn again, with the picture's. */
  readonly waterStaticsRegions: number;
  /** Footprints of moved props' shadows within which the water computed them. */
  readonly waterFootprints: number;
  /** Pixels of the region moved props' shadows were sought in and shaded again within (0: none). */
  readonly reshadePixels: number;
  /** The ambient occlusion was kept from the frame before and computed again only where what it reads changed and on the water (false: computed whole, or not at all). */
  readonly aoKept: boolean;
  /** Pixels of the CPU changed regions (`union_area`) when `aoKept` is true, `width * height` on >= 50% whole-pass fallback, or 0 when skipped or computed whole from scratch. */
  readonly aoChangedPixels: number;
}

export interface GanbateStereoViews {
  readonly left: { readonly eye: [number, number, number]; readonly target: [number, number, number] };
  readonly right: { readonly eye: [number, number, number]; readonly target: [number, number, number] };
  readonly rightAxis: [number, number, number];
  readonly ipdMetres: number;
}

export interface GanbatePickHit {
  instance: number;
  distance: number;
  point: [number, number, number];
}

export interface GanbateWorldPickHit {
  instance: number;
  distance: number;
  point: [number, number, number];
}

export interface GanbateXrTarget {
  readonly framebuffer: WebGLFramebuffer | null;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface GanbateGovernorSnapshot {
  readonly resolutionScale: number;
  readonly maxDynamicLights: number;
  readonly ambientParticles: boolean;
  readonly shadowTier: number;
  readonly tier: number;
  readonly rollingMeanMs: number;
}

export type GanbateQualityBudget = GanbateGovernorSnapshot;

/**
 * RGBA8 pixels (straight alpha), or a canvas, image bitmap, video or loaded image. The browser
 * copies the others to the GPU itself where it can (images only on WebGPU) and the engine reads
 * their pixels back when it cannot; both give the same bytes.
 */
export type GanbateImageSource =
  | { readonly width: number; readonly height: number; readonly data: ArrayLike<number> & ArrayBufferView }
  | HTMLCanvasElement
  | OffscreenCanvas
  | ImageBitmap
  | HTMLImageElement
  | HTMLVideoElement;

/**
 * A texture of one colour, filled on the GPU: no pixels are drawn, read back or copied. `clear` is
 * `[r, g, b, a]` from 0 to 1, straight alpha with sRGB-encoded channels like a canvas colour, so
 * the texture samples as a canvas filled with that colour would (sRGB or not). Every mip level
 * holds the colour. A later `updateTexture` of the same size replaces it, which suits a
 * placeholder shown until a picture is ready.
 */
export interface GanbateClearTexture {
  /** Whole pixels, at least 1. */
  readonly width: number;
  readonly height: number;
  readonly clear: readonly [number, number, number, number];
}

export interface GanbateMeshData {
  /** Three numbers per vertex. */
  readonly positions: ArrayLike<number>;
  readonly normals?: ArrayLike<number>;
  /** Two numbers per vertex. */
  readonly uvs?: ArrayLike<number>;
  readonly indices: ArrayLike<number>;
}

export interface GanbateMaterialDesc {
  /** Look detail rules match this name. */
  readonly name?: string;
  /** Linear RGBA. */
  readonly color?: readonly [number, number, number, number];
  readonly emissive?: Vec3;
  /** The emission follows the time of day's lamp level. */
  readonly lamp?: boolean;
  readonly roughness?: number;
  readonly metallic?: number;
  readonly shading?: 'standard' | 'foliage' | 'water' | 'unlit';
  /** Alpha-tested at this cutoff. */
  readonly alphaCutoff?: number;
  readonly baseTexture?: number | null;
  readonly normalTexture?: number | null;
  readonly emissiveTexture?: number | null;
  readonly normalScale?: number;
  readonly castsShadow?: boolean;
  readonly blend?: 'opaque' | 'alpha' | 'add';
  /** Drawn over the finished image, unlit, in exactly its colour. */
  readonly overlay?: boolean;
  /** `false`: drawn on top of nearer surfaces. */
  readonly depthTest?: boolean;
  /**
   * An opaque overlay that tests depth also writes it: overlays drawn after it hide behind it where
   * it is nearer (the solid pieces of a close-up drawn wholly in overlays).
   */
  readonly depthWrite?: boolean;
  /** Draw order among blended and overlay props: lower first (fractions slip one between two). */
  readonly order?: number;
  /**
   * An overlay drawn by a prop shader (`createShader`) instead of in its colour and texture; the
   * shader reads its base, normal and emissive textures as pictures to combine as it likes.
   */
  readonly shader?: number | null;
  /** Up to twenty numbers the prop shader reads (`ShadeInput.p0`..`p4`). */
  readonly params?: readonly number[];
}

export interface GanbateModelInfo {
  readonly images: readonly { readonly name: string; readonly mime: string; readonly srgb: boolean; readonly size: number }[];
  readonly nodes: readonly {
    readonly name: string;
    readonly parent: number | null;
    readonly mesh: number | null;
    readonly skin: number | null;
  }[];
  readonly meshes: readonly { readonly name: string; readonly targets: number; readonly targetNames: readonly string[] }[];
  /** Each clip: its name, its length in seconds and the nodes its channels move. */
  readonly clips: readonly {
    readonly name: string;
    readonly duration: number;
    readonly nodes: readonly number[];
  }[];
  /** Material names by glTF index. */
  readonly materials: readonly string[];
}

/**
 * A light a game hangs, shaded like the world's lamps: metres, linear colour, an intensity as a
 * cooked lamp's. A spot shines along `direction`, fully within `inner` radians of it and fading to
 * nothing at `outer`. It shines at every hour unless it `followsLamps` (lit only as the evening
 * lights the lamps). At most 64 at once.
 */
export interface GanbateLight {
  readonly position: Vec3;
  readonly range: number;
  readonly color: Vec3;
  readonly intensity: number;
  readonly direction?: Vec3;
  readonly inner?: number;
  readonly outer?: number;
  readonly followsLamps?: boolean;
  /**
   * How much of a spot's light the props' shadows take: 0 (the default) casts none, 1 leaves the
   * shadows without it. The opaque props whose materials cast shadows block it; the world does
   * not. At most 2 lights cast shadows at once, none reaching wider than 1.4 radians out.
   */
  readonly shadow?: number;
}

export interface GanbateNodeTransform {
  readonly translation: Vec3;
  /** Quaternion x, y, z, w. */
  readonly rotation: readonly [number, number, number, number];
  readonly scale: Vec3;
}

/** One authored entity of a cooked scene: its instances and lamps are runs of the world's. */
export interface GanbateEntityRecord {
  /** 16 hexadecimal digits, as in the scene file. */
  readonly id: string;
  readonly name: string;
  /** Index of the parent record (parents come first). */
  readonly parent: number | null;
  /** World matrix when cooked; moving the entity to `m` moves each of its instances `i` to `m * transform⁻¹ * i`. */
  readonly transform: readonly number[];
  readonly instances: readonly [number, number];
  readonly lights: readonly [number, number];
}

/** A node's footprint and height, centred on its position (its base). */
export type GanbateGraphBounds =
  | { readonly shape: 'aabb'; readonly halfExtents: Vec3; readonly surfaceY?: number }
  | { readonly shape: 'cylinder'; readonly radius: number; readonly height: number };

/** A node of the semantic scene graph; fields beyond these are the game's and are kept. */
export interface GanbateGraphNode {
  readonly id: string;
  readonly type: string;
  readonly position: Vec3;
  readonly yawDeg?: number;
  readonly bounds?: GanbateGraphBounds;
  readonly [field: string]: unknown;
}

export type GanbateGraphRelation =
  | 'on_top_of'
  | 'left_of'
  | 'right_of'
  | 'behind'
  | 'in_front_of'
  | 'facing';

export type GanbateGraphAnchor = 'center' | 'left' | 'right' | 'front' | 'back';

export interface GanbateGraphEdge {
  readonly from: string;
  readonly rel: GanbateGraphRelation;
  readonly to: string;
  readonly anchor?: GanbateGraphAnchor;
  readonly clearance?: number;
}

/**
 * The semantic scene graph (`crates/graph`): nodes and the spatial relations between
 * them. `stage` (`{floorY, bounds: {min: [x, z], max: [x, z]}}`) bounds the floor; other
 * sections are the game's and are kept.
 */
export interface GanbateGraph {
  readonly schema: 'ganbate.semantic.graph.v2';
  readonly nodes: readonly GanbateGraphNode[];
  readonly edges: readonly GanbateGraphEdge[];
  readonly [section: string]: unknown;
}

/** One edit of a graph (see `crates/graph/src/patch.rs`). */
export type GanbateGraphOp =
  | { readonly op: 'put'; readonly node: GanbateGraphNode }
  | { readonly op: 'remove'; readonly id: string }
  | { readonly op: 'set'; readonly id: string; readonly key: string; readonly value: unknown }
  | {
      readonly op: 'place';
      readonly id: string;
      readonly rel: Exclude<GanbateGraphRelation, 'facing'>;
      readonly to: string;
      readonly anchor?: GanbateGraphAnchor;
      readonly clearance?: number;
    }
  | { readonly op: 'face'; readonly id: string; readonly to: string | null }
  | { readonly op: 'graph'; readonly key: string; readonly value: unknown };

/** The graph solver's calls, on an engine or from `createGraphSolver`. */
export interface GanbateGraphSolver {
  graphCommit(
    graph: GanbateGraph | string,
    patch: readonly GanbateGraphOp[] | string,
    mode?: 'project' | 'reject',
  ): GanbateGraphCommit;
  graphCheck(
    graph: GanbateGraph | string,
    previous?: GanbateGraph | string | null,
    mode?: 'project' | 'reject',
  ): GanbateGraphCommit;
}

export interface GanbateGraphCommit {
  readonly graph: GanbateGraph;
  /** sha256 of the graph's canonical text: equal graphs have equal digests. */
  readonly digest: string;
  /** What the solver moved to keep its rules, in plain words. */
  readonly repairs: readonly string[];
}

export interface GanbateEntityTable {
  readonly entities: readonly GanbateEntityRecord[];
  /** The components the renderer does not draw, by entity id, and the scene's id and name. */
  readonly data: {
    readonly entities: Record<string, { readonly components: Record<string, unknown> }>;
    readonly scene?: string;
    readonly name?: string;
  } | null;
}

export interface GanbatePreparationStats {
  readonly pipelinesPending: number;
  readonly pipelinesReady: number;
  /** Accumulated pipeline preparation time, not elapsed startup time. */
  readonly pipelineMs: number;
}

/** Logical host-owned GPU allocations, not driver-reported physical memory. */
export interface GanbateResourceTotals {
  readonly liveCount: number;
  readonly peakCount: number;
  /** Cumulative underlying allocations, including resources since released. */
  readonly allocations: number;
  readonly estimatedBytes: number;
  readonly peakEstimatedBytes: number;
  readonly allocatedEstimatedBytes: number;
  /** Live resources whose size cannot be estimated; byte totals exclude them. */
  readonly unknownSizeCount: number;
  readonly unknownSizeAllocations: number;
}

export interface GanbateResourceStats {
  readonly buffers: GanbateResourceTotals;
  readonly textures: GanbateResourceTotals;
  /** Peaks describe concurrent totals, not the sum of per-kind peaks. */
  readonly total: GanbateResourceTotals;
}

export interface GanbateEngine {
  readonly api: 'webgpu' | 'webgl2';
  /** How frames reach the canvas (`CreateEngineOptions.present`); WebGL 2 is always 'direct'. */
  readonly present: 'direct' | 'settled';
  readonly adapter: string;
  /** The tone-map output grades each pixel once (`CreateEngineOptions.gradeOnce`). */
  readonly gradeOnce: boolean;
  errors(): string[];
  /** Resolves on context/device loss. The owner must invalidate and recreate this session. */
  readonly lost: Promise<string>;
  /** Waits for pipeline jobs and submitted GPU work. Call after preparing and rendering target views,
   * never every gameplay frame. Concurrent shader/pipeline additions are drained and fenced again;
   * finish required asset producers before calling, since arbitrary later uploads/frames are not
   * included. Does not finish capture-quality AO or declare unseen paths ready. */
  prepare(options?: { readonly signal?: AbortSignal }): Promise<void>;
  preparationStats(): GanbatePreparationStats;
  /** Snapshot of underlying host-owned GPU buffers/textures, including helper resources.
   * Texture estimates include mip levels, layers, samples and compressed blocks. Views are
   * not allocations. Excludes external canvas/XR images, driver padding/overhead, pipeline
   * internals, and CPU/WASM heaps. Live counts clear on destroy/loss; peaks and cumulative
   * allocations remain available for this session. No GPU query or synchronization. */
  resourceStats(): GanbateResourceStats;
  /**
   * Sizes the canvas to its CSS box times `dpr` (default: the device pixel ratio). `box`: the CSS
   * box the page observed (a page drawing every frame), read instead of the canvas's, which
   * forces a layout whenever the page changed since the last.
   */
  fitCanvas(dpr?: number, box?: { readonly width: number; readonly height: number } | null): void;
  /** The size the last frame was drawn at, in device pixels. */
  size(): { width: number; height: number };
  setLook(look: object | string): void;
  setView(view: GanbateView): void;
  /** Switches the renderer quality preset dynamically at runtime. */
  setQuality(mode: GanbateQualityMode): boolean;
  /** Latest per-frame draw, cull, cache, and pass-skip telemetry, or `null` if unavailable. */
  frameStats(): GanbateFrameStats | null;
  cacheStats(): GanbateCacheStats | null;
  /** Selects stereo XR eye (`'mono' | 'left' | 'right'` or `-1 | 0 | 1`) with IPD in metres (`0.050..=0.078`, default `0.063`). */
  setStereoEye(eye?: GanbateStereoEyeName | GanbateStereoEye, ipdMetres?: number): boolean;
  /** Parallel-axis left/right stereo view pair derived from the current camera and IPD, or `null` if unavailable. */
  stereoViews(): GanbateStereoViews | null;
  /** Underlying `WebGL2RenderingContext` on `'webgl2'` (for `gl.makeXRCompatible()` / `XRWebGLLayer`), or `null` on `'webgpu'`. */
  glContext(): WebGL2RenderingContext | null;
  /** Sets the active WebXR eye framebuffer and viewport on `'webgl2'` (`null` restores default canvas blit); returns `false` on `'webgpu'`. */
  setXrTarget(target: GanbateXrTarget | null): boolean;
  /** Records a completed frame duration (`dtMs`, ms) into the `120Hz` (`8.333ms`) governor and returns its snapshot, or `null` if unavailable. */
  governorRecord(dtMs: number): GanbateGovernorSnapshot | null;
  /** Queries the current `120Hz` (`8.333ms`) governor snapshot without recording a frame sample, or `null` if unavailable. */
  governorQuery(): GanbateGovernorSnapshot | null;
  /** Resets the `120Hz` governor rolling window and restores top quality tier (`3`). */
  governorReset(): boolean;
  /** Legacy alias for `governorRecord(dtMs)`. */
  recordFrameBudget(dtMs: number): GanbateGovernorSnapshot | null;
  /** Legacy alias for `governorQuery()`. */
  frameBudget(): GanbateGovernorSnapshot | null;
  /** Legacy alias for `governorReset()`. */
  resetFrameGovernor(): boolean;
  /** Time of day in hours and the animation clock in seconds. */
  setClock(hours: number, seconds?: number): void;
  /** The world's lamps `boost` times as bright as the hour lights them, glow and light alike (1: as it does). */
  setLampBoost(boost: number): void;
  setWeather(preset: string): void;
  /** Floating cherry-blossom petal density in `[0, 1]` (`0` = none, `1` = full sakura drift). */
  setPetals(amount: number): void;
  /** Draws and presents a frame; false when it skipped (GPU busy). */
  render(): boolean;
  frames(): number;
  /**
   * Baked vertex ambient-occlusion convergence in [0, 1]. The world draws at once and its AO
   * refines over the following frames (nearest the camera first), and again after world edits.
   */
  aoProgress(): number;
  /**
   * Does up to `samples` vertices' worth of the ambient-occlusion bake between frames (occluders
   * first, then samples nearest the camera; a sample is a few µs in wasm): spend idle time on it
   * with your own clock. Returns true when there was work, false once converged or while edits
   * settle.
   */
  stepAo(samples: number): boolean;
  /** Completes the baked ambient occlusion now (a capture that must not depend on frame count). */
  finishAo(): void;
  /** Static WebGPU render-bundle cache telemetry (`{ cached, candidates, replays }`). */
  bundleStats(): { cached: number; candidates: number; replays: number };
  /** The last frame's pixels (RGBA rows, top first). */
  capture(): Promise<{ width: number; height: number; rgba: Uint8ClampedArray }>;
  /** Waits for submitted GPU work (WebGPU; immediate on WebGL 2). */
  idle(): Promise<void>;
  /**
   * Times each pass of the frames drawn from now on (true) on the GPU, drawing one frame at a
   * time, or stops (false); each call starts the means afresh.
   */
  setPassTiming(on: boolean): void;
  /** The timed frames' mean GPU time a pass, in drawing order, and a frame's. */
  passTiming(): GanbatePassTiming;

  createTexture(source: GanbateImageSource | GanbateClearTexture, options?: { readonly srgb?: boolean }): number;
  /** New pixels for a texture from a source of the texture's size. */
  updateTexture(texture: number, source: GanbateImageSource): void;
  destroyTexture(texture: number): void;
  createMesh(mesh: GanbateMeshData): number;
  /** New positions (and normals) for a mesh of the same vertex count. */
  updateMesh(mesh: number, data: { readonly positions: ArrayLike<number>; readonly normals?: ArrayLike<number> }): void;
  destroyMesh(mesh: number): void;
  createMaterial(desc: GanbateMaterialDesc): number;
  /** Replaces the whole description. */
  updateMaterial(material: number, desc: GanbateMaterialDesc): void;
  destroyMaterial(material: number): void;
  /**
   * Compiles a prop shader: WGSL defining `fn shade(in: ShadeInput) -> vec4f`, returning straight
   * linear colour and alpha, which may call the engine's shader functions but reads nothing
   * besides its input (uv, world, normal, tint, color, the material's textures sampled at uv as
   * `base`, `normal_map` and `emissive_map`, and its params as `p0`..`p4`) and those textures
   * (`base_tex`, `normal_tex`, `emissive_tex` with `material_sampler`, at any uv or mip bias). It
   * lasts as long as the engine.
   */
  createShader(source: string): number;
  /** New params for a material drawn by a prop shader, without a rebuild. */
  setMaterialParams(material: number, params: readonly number[]): void;
  createInstance(mesh: number, material: number, matrix: Matrix4): number;
  setInstance(instance: number, matrix: Matrix4, visible?: boolean): void;
  setInstances(list: readonly { readonly instance: number; readonly matrix: Matrix4; readonly visible?: boolean }[]): void;
  setInstanceMaterial(instance: number, material: number): void;
  /** Multiplies the material's colour and alpha. */
  setInstanceTint(instance: number, tint: Rgba): void;
  /** Pick layers (bit mask); 0: never picked. New instances: 1. */
  setInstancePick(instance: number, layers: number): void;
  destroyInstance(instance: number): void;
  /** Hangs a light (a point light, or a spot with a `direction`); returns its handle. */
  createLight(light: GanbateLight): number;
  setLight(light: number, desc: GanbateLight): void;
  destroyLight(light: number): void;
  /** Where a world point lands in CSS pixels of the canvas, with its depth; null behind the camera. */
  project(point: Vec3): { x: number; y: number; depth: number } | null;
  /** The visible prop under a CSS pixel on one of `layers`. */
  pick(cssX: number, cssY: number, layers?: number): GanbatePickHit | null;
  /** The visible prop along a 3D world-space ray `(origin, direction)` on one of `layers`. */
  pickRay(origin: Vec3, direction: Vec3, layers?: number): GanbatePickHit | null;

  /** How many instances the cooked world has. */
  worldInstances(): number;
  /** World instance `index`'s matrix and whether it is shown. */
  worldInstance(index: number): { matrix: number[]; visible: boolean };
  /**
   * Moves world instance `index` (an object of a cooked scene; `worldEntities` lists each
   * entity's instances) and shows or hides it. It stays lit, shadowed and mapped like the rest
   * of the world.
   */
  setWorldInstance(index: number, matrix: Matrix4, visible?: boolean): void;
  /** Moves world lamp `index` (a cooked point light). */
  setWorldLight(index: number, position: Vec3): void;
  /**
   * Starts (or restarts) simulating the cooked world's physics (its `rigid_body` and `collider`
   * components) from the authored state. Returns false when the world has none, or when they
   * could not be built: `physicsError()` then says why.
   */
  physicsStart(): boolean;
  /**
   * Steps the simulation `steps` times (default 1, at most 64 a call) by `dt` seconds each (at
   * most 1/15), then moves the instances and lamps of the bodies that moved (with their
   * children's). Sleeping and still bodies cost nothing; several steps in one call move things
   * once. Steps past 64 are not run, so a host that fell further behind (or passes a frame count
   * or milliseconds) loses that time instead of freezing the page while it catches up.
   */
  physicsStep(dt: number, steps?: number): boolean;
  /** Stops simulating and puts every moved instance and lamp back where it was cooked. */
  physicsStop(): void;
  /** Why the world's physics components could not be built (the entity named), or null. */
  physicsError(): string | null;
  /** The simulation's state hash as 16 hexadecimal digits (equal to a native run's), or null. */
  physicsHash(): string | null;
  /** The cooked world's instance under a CSS pixel of the canvas, or null. */
  pickWorld(cssX: number, cssY: number): GanbateWorldPickHit | null;
  /** The cooked world's instance along a 3D world-space ray `(origin, direction)`, or null. */
  pickWorldRay(origin: Vec3, direction: Vec3): GanbateWorldPickHit | null;
  /** The world's entity table, or null when it was cooked without one. */
  worldEntities(): GanbateEntityTable | null;
  /**
   * Commits `patch` to `graph` through the engine's spatial solver ('project' repairs and
   * reports, 'reject' refuses); throws with the reason when the patch is malformed or refused.
   * `graph` itself never changes.
   */
  graphCommit(
    graph: GanbateGraph | string,
    patch: readonly GanbateGraphOp[] | string,
    mode?: 'project' | 'reject',
  ): GanbateGraphCommit;
  /**
   * Checks a whole graph, as written by hand or received from another participant, against
   * `previous` (null when opening it): changed relations place their nodes, moved nodes relate
   * anew, and every node is kept to the solver's rules. Throws with the reason when refused.
   */
  graphCheck(
    graph: GanbateGraph | string,
    previous?: GanbateGraph | string | null,
    mode?: 'project' | 'reject',
  ): GanbateGraphCommit;

  /** Unified pure-Rust `ganbate-runtime` stage, prefab, sequencer, VFX, audio & anchor engine. */
  readonly stage: GanbateStageRuntime;

  /** Loads a GLB; its images are decoded into textures. The optional signal cancels this
   * load only. Failure/cancellation discards partial model/texture allocations; engine
   * destruction or device loss cancels all outstanding model loads. Missing image decode
   * keeps the existing zero-texture fallback; callers decide whether that is acceptable.
   * Requires SDK and WASM built together. Successful textures remain caller-owned. */
  loadModel(source: string | ArrayBuffer | Uint8Array, options?: { readonly signal?: AbortSignal }): Promise<{ model: number; info: GanbateModelInfo; textures: number[] }>;
  /** Destroys a model and its instances; its textures stay. */
  destroyModel(model: number): void;
  /** The material made for the model's glTF material `index`. */
  modelMaterial(model: number, index: number): number;
  createModelInstance(model: number, matrix: Matrix4): number;
  setModelInstance(instance: number, matrix: Matrix4, visible?: boolean): void;
  destroyModelInstance(instance: number): void;
  modelRest(instance: number): void;
  /** Snapshots `instance`'s current pose inside Rust WASM memory for zero-copy Hermite cross-fade. */
  snapshotModelPose(instance: number): void;
  /** Evaluates clips, cross-fade, Look-At, Two-Bone IK, bone offsets, morphs, and GPU commit in one WASM call. */
  poseModelClip(instance: number, packet: Float32Array | readonly number[]): void;
  /** Mixes clip `clip` at `time` seconds into the pose; weight 1 replaces what it animates. */
  modelClip(instance: number, clip: number, time: number, weight?: number): void;
  modelNode(instance: number, node: number): GanbateNodeTransform;
  setModelNode(instance: number, node: number, transform: GanbateNodeTransform): void;
  modelMorph(instance: number, node: number, target: number, weight: number): void;
  /**
   * Applies the pose to what is drawn: node transforms, the joints its skinned meshes follow (on
   * the GPU) and morphs (on the CPU, where the weight of a target that moves a mesh's vertices
   * changed).
   */
  updateModel(instance: number): void;
  /** A node's world matrix as of the last update. */
  modelNodeWorld(instance: number, node: number): Float32Array;
  setModelNodeVisible(instance: number, node: number, visible: boolean): void;
  setModelTint(instance: number, tint: Rgba): void;
  /** The model instance and node a picked prop instance draws, or null. */
  modelOwner(propInstance: number): { instance: number; node: number } | null;
  /** Releases the engine's GPU objects. */
  destroy(): void;
}

export interface GanbateCapturedFrame {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8ClampedArray;
}

export interface StartSelfTestOptions {
  readonly canvas: HTMLCanvasElement;
  readonly wasm: string | ArrayBuffer | ArrayBufferView | WebAssembly.Instance;
  readonly api?: GanbateApi;
  readonly sizeCanvas?: () => void;
  readonly onPhase?: (text: string) => void;
  readonly onLog?: (level: number, text: string) => void;
  readonly onError?: (text: string) => void;
}

export interface GanbateSelfTestResult {
  readonly adapter: string;
  readonly format: string;
  readonly pixels: GanbateCapturedFrame;
  errors(): string[];

}

export interface StartPlayerOptions {
  readonly canvas: HTMLCanvasElement;
  readonly wasm: string | ArrayBuffer | ArrayBufferView | WebAssembly.Instance;
  readonly api?: GanbateApi;
  readonly present?: 'direct' | 'settled';
  readonly bundles?: boolean;
  readonly scene: string;
  readonly look?: string;
  readonly query?: string;
  readonly sizeCanvas?: () => void;
  readonly onPhase?: (text: string, progress: number) => void;
  readonly onLog?: (level: number, text: string) => void;
  readonly onStatus?: (text: string) => void;
  readonly onError?: (text: string) => void;
}

export interface GanbatePlayerController {
  readonly adapter: string;
  readonly format: string;
  readonly views: readonly string[];
  readonly exports: WebAssembly.Exports & { readonly memory: WebAssembly.Memory };
  errors(): string[];

  frames(): number;
  key(code: number, down: boolean): void;
  stop(): void;
  capture(): Promise<GanbateCapturedFrame>;
}

export interface GanbateGpuInfo {
  readonly api: 'webgpu' | 'webgl2';
  readonly adapter?: { readonly info?: { readonly vendor?: string } };
  readonly renderer?: string;
  readonly ext?: { readonly colorFloat?: unknown };
}

export interface GanbateHostOptions {
  /** Allocate pending numeric pipeline handles; await host.prepare before submitting them. */
  readonly stagedPipelines?: boolean;
  readonly onLog?: (level: number, text: string) => void;
  readonly onStatus?: (text: string) => void;
  readonly onError?: (text: string) => void;
  readonly settled?: boolean;
  readonly bundles?: boolean;
  readonly checkErrors?: boolean;
}

export interface GanbateStageCamera {
  readonly eye: readonly [number, number, number];
  readonly target: readonly [number, number, number];
  readonly up: readonly [number, number, number];
  readonly fov_y_deg: number;
  readonly aspect: number;
}

export interface GanbateProjectedAnchor {
  readonly id: string;
  readonly entity_id: string;
  readonly world_pos: readonly [number, number, number];
  readonly x: number;
  readonly y: number;
  readonly depth: number;
  readonly visible: boolean;
  readonly on_screen: boolean;
}

export interface GanbateStageEntitySnapshot {
  readonly id: string;
  readonly name: string;
  readonly parent: string | null;
  readonly visible: boolean;
  readonly world_pos: readonly [number, number, number];
  readonly world_matrix: readonly number[];
}

export interface GanbateCharacterSnapshot {
  readonly position: readonly [number, number, number];
  readonly feet: readonly [number, number, number];
  readonly velocity: readonly [number, number, number];
  readonly facing_yaw_rad: number;
  readonly horizontal_speed: number;
  readonly grounded: boolean;
  readonly sprinting: boolean;
  readonly crouching: boolean;
  readonly stepped_up: boolean;
  readonly anim_state?: 'idle' | 'walk' | 'run' | 'crouch' | 'airborne';
  readonly gaze_yaw_deg?: number;
  readonly gaze_pitch_deg?: number;
  readonly anim_clips?: readonly {
    readonly clip: string;
    readonly weight: number;
    readonly time_s: number;
  }[];
}

export interface GanbateStreamTelemetry {
  readonly center_cell: readonly [number, number] | null;
  readonly active_full_cells: number;
  readonly hlod_proxy_cells: number;
  readonly loaded_this_tick: number;
  readonly evicted_this_tick: number;
  readonly resident_bytes: number;
  readonly peak_resident_bytes: number;
  readonly resident_foliage: number;
  readonly origin_rebases: number;
}

export interface GanbateStageTickReport {
  readonly steps: number;
  readonly total_steps: number;
  readonly sim_time_s: number;
  readonly state_hash: string;
  readonly physics_hash: string | null;
  readonly camera: GanbateStageCamera;
  readonly anchors: readonly GanbateProjectedAnchor[];
  readonly skeletal: readonly {
    readonly target: string;
    readonly clip: string;
    readonly clip_time_s: number;
    readonly weight: number;
  }[];
  readonly vfx: {
    readonly active_particles: number;
    readonly additive_particles: number;
    readonly alpha_particles: number;
    readonly within_budget: boolean;
    readonly fired_bursts: readonly {
      readonly instance_id: string;
      readonly effect: string;
      readonly target: string;
    }[];
  };
  readonly audio: {
    readonly active_voices: number;
    readonly peak_db: number;
    readonly fired_cues: readonly {
      readonly bus: string;
      readonly cue: string;
      readonly gain_db: number;
      readonly pitch_semitones: number;
      readonly voice_handle: number | null;
    }[];
  };
  readonly character?: GanbateCharacterSnapshot;
  readonly streaming?: GanbateStreamTelemetry;
  readonly landmarks?: {
    readonly active_id: string | null;
    readonly active_label: string | null;
    readonly discovered: readonly string[];
    readonly total: number;
    readonly recent_events: readonly {
      readonly id: string;
      readonly label: string;
      readonly kind: 'entered' | 'exited';
    }[];
    readonly nearest_undiscovered?: {
      readonly id: string;
      readonly label: string;
      readonly distance_m: number;
      readonly bearing_deg: number;
    } | null;
  };
  readonly physics_impacts?: number;
  readonly env?: GanbateWorldEnvironment;
  readonly camera_mode?: 'third_person' | 'first_person' | 'aerial_overlook';
  readonly entities?: readonly GanbateStageEntitySnapshot[];
}

export interface GanbateWorldEnvironment {
  readonly time_of_day_hours: number;
  readonly day_cycle_speed: number;
  readonly weather: string;
  readonly petals: number;
}

export interface GanbateGlbMesh {
  readonly positions: Float32Array;
  readonly normals: Float32Array | null;
  readonly uvs: Float32Array | null;
  readonly indices: Uint32Array;
}

export interface GanbateSpawnPrefabRequest {
  readonly prefab: string;
  readonly instance_id: string;
  readonly parent?: string | null;
  readonly transform?: {
    readonly translation?: readonly [number, number, number];
    readonly rotation?: readonly [number, number, number];
    readonly scale?: readonly [number, number, number];
  };
  readonly overrides?: Readonly<Record<string, Readonly<Record<string, unknown>>>>;
}

export interface GanbateStageGpuStats {
  readonly gpu_cells: number;
  readonly gpu_foliage_instances: number;
  readonly gpu_entities: number;
  readonly gpu_particles: number;
  readonly terrain_revision: number;
  readonly gpu_cooked_chunks?: number;
  readonly gpu_npc_walkers?: number;
}

export interface GanbateStageAudioOutput {
  /** Resumes browser AudioContext (call from a user gesture). */
  resume(): Promise<void>;
  /** Stops pulling stereo PCM from Rust and closes the audio output. */
  dispose(): void;
  /** Whether the WebAudio output stream is actively running. */
  isRunning(): boolean;
}

/** Unified pure-Rust `ganbate-runtime` (`StageRuntime`) running inside `ganbate_web.wasm`. */
export interface GanbateStageRuntime {
  reset(fixedDt?: number): void;
  registerPrefab(assetId: string, doc: Record<string, unknown> | string): void;
  loadScene(doc: Record<string, unknown> | string): number;
  spawnPrefab(req: GanbateSpawnPrefabRequest): readonly string[];
  despawn(entityId: string): number;
  registerVfx(asset: Record<string, unknown> | string): void;
  registerSequence(id: string, sequence: Record<string, unknown> | string): void;
  playSequence(id: string, speed?: number): void;
  scrubSequence(id: string, timeMs: number, includeEntities?: boolean): GanbateStageTickReport;
  stopSequence(id: string): boolean;
  setCamera(
    eye: readonly [number, number, number],
    target: readonly [number, number, number],
    fovYDeg?: number,
    aspect?: number,
  ): void;
  registerAnchor(
    id: string,
    entityId: string,
    localOffset?: readonly [number, number, number],
  ): void;
  stepFixed(steps: number, includeEntities?: boolean): GanbateStageTickReport;
  advance(dtS: number, includeEntities?: boolean): GanbateStageTickReport;
  spawnPlayer(entityId: string, spawnFeet: readonly [number, number, number]): void;
  setAction(action: string, pressed: boolean): void;
  setAnalogMove(x: number, z: number): void;
  addLookDelta(yawRad: number, pitchRad: number): void;
  initOpenWorldIsland(
    columns?: number,
    rows?: number,
    cellSizeM?: number,
    seed?: number,
  ): {
    readonly active_full_cells: number;
    readonly hlod_proxy_cells: number;
    readonly resident_bytes: number;
    readonly resident_foliage: number;
  };
  sculptTerrain(
    brush: 'raise' | 'lower' | 'smooth' | 'flatten',
    cx: number,
    cz: number,
    radiusM: number,
    strength: number,
    targetY?: number,
  ): number;
  terrainHeight(x: number, z: number): number;
  /**
   * Synchronizes `StageRuntime` (streamed terrain cells, biome splatmap, water, instanced foliage,
   * 3D player rig + Verlet scarf, and VFX billboards) directly into the live WebGPU/WebGL 2 `Renderer`.
   */
  syncRenderer(syncCamera?: boolean): GanbateStageGpuStats;
  /** Releases GPU props owned by the stage-to-renderer bridge without stopping the renderer. */
  clearRenderer(): void;
  /** Triggers a spatial/bus audio cue directly in `ganbate-audio`'s stereo `VoicePool`. */
  triggerAudio(
    bus: string,
    cue: string,
    gainDb?: number,
    pitchSemitones?: number,
  ): { readonly bus: string; readonly cue: string; readonly active: boolean };
  /** Spawns a world-space VFX emitter instance from a registered `ganbate.vfx/1` asset. */
  spawnVfx(
    instanceId: string,
    assetId: string,
    position: readonly [number, number, number],
    scale?: number,
  ): void;
  /** Active sample rate (Hz) of `ganbate-audio`'s stereo mixer. */
  audioSampleRate(): number;
  /** Pulls `frames` interleaved stereo `Float32Array` PCM samples (`[L0, R0, ...]`) from `ganbate-audio`. */
  pullAudioPcm(frames?: number): Float32Array;
  /** Upserts a live `StageWorld` entity (`id`, `name`, `parent`, `transform`, `components`). */
  upsertEntity(entity: Record<string, unknown> | string): void;
  /** Casts a ray from normalized device coords `(ndcX, ndcY)` (`[-1..1]`) onto the sculpted terrain. */
  raycastTerrainScreen(ndcX: number, ndcY: number): readonly [number, number, number] | null;
  /** Populates architectural coastal-island landmarks on `StageWorld`, returning entity count. */
  populateIslandLandmarks(): number;
  /** Spawns a live 160 Hz dynamic rigid-body boulder (`'sphere'`) or crate (`'box'`) on the stage. */
  spawnDynamicProp(
    id: string,
    shape: 'sphere' | 'box',
    position: readonly [number, number, number],
    size?: number,
    rgb?: readonly [number, number, number],
  ): void;
  /** Registers a declarative procedural synth recipe (`SynthRecipe`) under `cueId` in `ganbate-audio`. */
  registerSynthRecipe(cueId: string, recipe: Record<string, unknown> | string): number;
  /** Synthesizes a declarative procedural synth recipe into interleaved stereo `Float32Array` PCM in pure Rust. */
  synthesizeRecipe(
    recipe: Record<string, unknown> | string,
    sampleRate?: number,
    pitchRate?: number,
  ): Float32Array;
  /** Synthesizes a deterministic stereo room reverb impulse response (`Float32Array` interleaved stereo) in pure Rust. */
  synthesizeReverbImpulse(sampleRate?: number, seconds?: number, seed?: number): Float32Array;
  /** Evaluates packed ballistic billboard particles (`20 f32`/particle -> `12 f32`/particle) in pure Rust. */
  evalBallisticBurst(
    packedInputs: Float32Array,
    ageS: number,
    camFacing: readonly [number, number, number, number],
  ): { readonly alive: number; readonly out: Float32Array };
  /** Evaluates packed exponential-drag flutter/drift particles (`13 f32`/particle -> `11 f32`/particle) in pure Rust. */
  evalFlutterDrift(
    packedInputs: Float32Array,
    timeS: number,
    totalDurationS: number,
    fadeDurationS: number,
    groundY: number,
    drag?: number,
  ): { readonly enabled: number; readonly out: Float32Array };
  /** Decodes a GLB in pure Rust and extracts its first node's first mesh primitive in node space. */
  extractGlbMesh(bytes: ArrayBuffer | Uint8Array): GanbateGlbMesh;
  /** Configures deterministic solar time-of-day (hours), day-cycle speed (hours/sec), weather preset, and petals density. */
  setEnvironment(hours: number, dayCycleSpeed: number, weather: string, petals: number): void;
  /** Serializes open-world sculpted terrain deltas, player pose, discovered landmarks, and atmosphere to compact JSON. */
  exportWorldState(): string;
  /** Restores open-world sculpted terrain deltas, player pose, discovered landmarks, and atmosphere from JSON. */
  importWorldState(doc: Record<string, unknown> | string): number;
  /** Switches the active open-world camera mode (`'third_person'`, `'first_person'`, `'aerial_overlook'`). */
  setCameraMode(mode: 'third_person' | 'first_person' | 'aerial_overlook'): string;
  /** Fast-travels the playable character to a landmark trigger (`id` or `'next'`), returning feet `[x, y, z]`. */
  warpToLandmark(landmarkId: string): readonly [number, number, number];
  /** Computes a slope/water-aware A* terrain path to a landmark (`id` or `'next'`) and places guide beacons. */
  guideToLandmark(landmarkId?: string): {
    readonly waypoints: readonly (readonly [number, number, number])[];
    readonly total_length_m: number;
    readonly nodes_expanded: number;
  };
  /** Launches a smooth multi-stop cinematic aerial camera tour over all island landmarks. */
  startCameraTour(durationS?: number): { readonly stops: number; readonly active: boolean };
  /** Cancels any active cinematic camera flight immediately. */
  cancelCameraFlight(): void;
  /** Evaluates a pure-Rust Catmull-Rom camera rail across keyframe stops at `progress` in `[0, 1]`. */
  evalCameraPath(
    stops: readonly {
      readonly eye: readonly [number, number, number];
      readonly target: readonly [number, number, number];
      readonly fov_y_deg?: number;
    }[],
    progress: number,
    aspect?: number,
  ): {
    readonly eye: readonly [number, number, number];
    readonly target: readonly [number, number, number];
    readonly fov_y_deg: number;
  };
  /** Attaches a cooked multi-cell `.gbew` chunk manifest (`ganbate.world-manifest/1`) and returns initial residency diff. */
  attachChunkManifest(
    manifest: Record<string, unknown> | string,
    maxResidentBytes?: number,
  ): GanbateChunkResidencyDiff;
  /** Reconciles the attached `.gbew` chunk loader around the active player/camera focus. */
  reconcileChunks(): GanbateChunkResidencyDiff;
  /** Marks a cooked `.gbew` chunk as resident in the streaming chunk loader. */
  markChunkLoaded(
    cx: number,
    cz: number,
    tier: 'active_full' | 'hlod_proxy',
    byteLength: number,
    payloadHashHex?: string,
  ): { readonly ok: boolean; readonly resident_count: number; readonly resident_bytes: number };
  /** Decodes a fetched cooked `.gbew` chunk binary, verifies its hash, uploads its mesh directly to the GPU bridge, and marks it resident. */
  uploadChunkGbew(
    cx: number,
    cz: number,
    tier: 'active_full' | 'hlod_proxy',
    bytes: ArrayBuffer | Uint8Array,
    payloadHashHex?: string,
  ): {
    readonly ok: boolean;
    readonly resident_count: number;
    readonly resident_bytes: number;
    readonly gpu_cooked_chunks: number;
    readonly uploaded_meshes: number;
  };
  /** Spawns autonomous terrain-following GPU-skinned NPC patrol walkers on the open-world island. */
  populateIslandNpcs(): number;
  /** Attaches a loaded skinned glTF/GLB model (`modelId`) to the live open-world playable character rig. */
  attachPlayerModel(
    modelId: number,
    scale?: number,
    yawOffsetDeg?: number,
  ): { readonly instance: number; readonly attached: boolean };
  /** Uploads and attaches the engine's built-in 16-joint GPU-skinned explorer avatar with 5 locomotion clips. */
  attachBuiltinAvatar(): { readonly instance: number; readonly attached: boolean };
  /** Detaches any bound skinned GLB player avatar, reverting to the articulated fallback rig. */
  detachPlayerModel(): void;
  /** Runs the canonical 160 Hz open-world parity scenario matching native `ganbate-player --verify-parity` bit-for-bit. */
  runParityScenario(): GanbateOpenWorldParitySummary;
  dispose(): void;
}

export interface GanbateChunkLoadRequest {
  readonly cx: number;
  readonly cz: number;
  readonly tier: 'active_full' | 'hlod_proxy';
  readonly url: string;
  readonly byteOffset: number;
  readonly byteLength: number;
  readonly contentHash: string;
  readonly distanceM: number;
}

export interface GanbateChunkResidencyDiff {
  readonly manifest_hash: string;
  readonly load: readonly GanbateChunkLoadRequest[];
  readonly unload: readonly { readonly cx: number; readonly cz: number }[];
  readonly resident_count: number;
  readonly resident_bytes: number;
}

export interface GanbateOpenWorldParitySummary {
  readonly total_steps: number;
  readonly state_hash: string;
  readonly physics_hash: string | null;
  readonly chunk_manifest_hash: string;
  readonly resident_chunks: number;
  readonly resident_chunk_bytes: number;
  readonly active_full_cells: number;
  readonly hlod_proxy_cells: number;
  readonly nav_waypoints: number;
  readonly landmarks_total: number;
  readonly physics_impacts: number;
  readonly player_feet: readonly [number, number, number];
  readonly camera_eye: readonly [number, number, number];
}
