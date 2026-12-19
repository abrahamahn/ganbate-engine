import { scratchFor, type WasmScratch } from './graph-solver.ts';
import type { GanbateWasmExports } from './internal-types.ts';
import type {
  GanbateSpawnPrefabRequest,
  GanbateStageRuntime,
  GanbateStageTickReport,
} from './types.ts';

const DEFAULT_FIXED_DT = 1 / 160;

/**
 * Wraps the unified `ganbate-runtime` (`ganbate_stage_*`) WASM exports on `x`.
 */
export function stageCalls(
  x: Pick<
    GanbateWasmExports,
    | 'memory'
    | 'ganbate_stage_reset'
    | 'ganbate_stage_register_prefab'
    | 'ganbate_stage_load_scene'
    | 'ganbate_stage_spawn_prefab'
    | 'ganbate_stage_despawn'
    | 'ganbate_stage_register_vfx'
    | 'ganbate_stage_register_sequence'
    | 'ganbate_stage_play_sequence'
    | 'ganbate_stage_scrub_sequence'
    | 'ganbate_stage_stop_sequence'
    | 'ganbate_stage_set_camera'
    | 'ganbate_stage_register_anchor'
    | 'ganbate_stage_step_fixed'
    | 'ganbate_stage_advance'
    | 'ganbate_stage_result'
    | 'ganbate_stage_spawn_player'
    | 'ganbate_stage_set_action'
    | 'ganbate_stage_set_analog_move'
    | 'ganbate_stage_add_look_delta'
    | 'ganbate_stage_init_open_world_island'
    | 'ganbate_stage_sculpt_terrain'
    | 'ganbate_stage_terrain_height'
  >,
  scratch: WasmScratch,
): GanbateStageRuntime {
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();

  const reqExport = <T extends (...args: never[]) => number>(fn: T | undefined, name: string): T => {
    if (!fn) throw new Error(`ganbate_web.wasm is missing export '${name}'`);
    return fn;
  };

  const toBytes = (v: unknown) => encoder.encode(typeof v === 'string' ? v : JSON.stringify(v));

  const readJson = <T>(len: number, label: string): T => {
    const resultFn = reqExport(x.ganbate_stage_result, 'ganbate_stage_result');
    const out = scratch.reserve(Math.max(len, 4));
    resultFn(out, len);
    const parsed = JSON.parse(decoder.decode(new Uint8Array(x.memory.buffer, out, len))) as T & {
      readonly error?: string;
    };
    if (parsed.error) throw new Error(`${label}: ${parsed.error}`);
    return parsed;
  };

  return {
    reset(fixedDt = DEFAULT_FIXED_DT) {
      const fn = reqExport(x.ganbate_stage_reset, 'ganbate_stage_reset');
      readJson(fn(fixedDt), 'stage.reset');
    },
    registerPrefab(assetId, doc) {
      const fn = reqExport(x.ganbate_stage_register_prefab, 'ganbate_stage_register_prefab');
      const [idB, docB] = [encoder.encode(assetId), toBytes(doc)];
      const [idP, docP] = scratch.place(idB, docB);
      readJson(fn(idP, idB.byteLength, docP, docB.byteLength), 'stage.registerPrefab');
    },
    loadScene(doc) {
      const fn = reqExport(x.ganbate_stage_load_scene, 'ganbate_stage_load_scene');
      const docB = toBytes(doc);
      const [docP] = scratch.place(docB);
      const res = readJson<{ readonly entities: number }>(fn(docP, docB.byteLength), 'stage.loadScene');
      return res.entities;
    },
    spawnPrefab(req: GanbateSpawnPrefabRequest) {
      const fn = reqExport(x.ganbate_stage_spawn_prefab, 'ganbate_stage_spawn_prefab');
      const reqB = toBytes(req);
      const [reqP] = scratch.place(reqB);
      const res = readJson<{ readonly spawned: readonly string[] }>(
        fn(reqP, reqB.byteLength),
        'stage.spawnPrefab',
      );
      return res.spawned;
    },
    despawn(entityId) {
      const fn = reqExport(x.ganbate_stage_despawn, 'ganbate_stage_despawn');
      const idB = encoder.encode(entityId);
      const [idP] = scratch.place(idB);
      const res = readJson<{ readonly removed: number }>(fn(idP, idB.byteLength), 'stage.despawn');
      return res.removed;
    },
    registerVfx(asset) {
      const fn = reqExport(x.ganbate_stage_register_vfx, 'ganbate_stage_register_vfx');
      const docB = toBytes(asset);
      const [docP] = scratch.place(docB);
      readJson(fn(docP, docB.byteLength), 'stage.registerVfx');
    },
    registerSequence(id, sequence) {
      const fn = reqExport(x.ganbate_stage_register_sequence, 'ganbate_stage_register_sequence');
      const [idB, docB] = [encoder.encode(id), toBytes(sequence)];
      const [idP, docP] = scratch.place(idB, docB);
      readJson(fn(idP, idB.byteLength, docP, docB.byteLength), 'stage.registerSequence');
    },
    playSequence(id, speed = 1.0) {
      const fn = reqExport(x.ganbate_stage_play_sequence, 'ganbate_stage_play_sequence');
      const idB = encoder.encode(id);
      const [idP] = scratch.place(idB);
      readJson(fn(idP, idB.byteLength, speed), 'stage.playSequence');
    },
    scrubSequence(id, timeMs, includeEntities = false) {
      const fn = reqExport(x.ganbate_stage_scrub_sequence, 'ganbate_stage_scrub_sequence');
      const idB = encoder.encode(id);
      const [idP] = scratch.place(idB);
      return readJson<GanbateStageTickReport>(
        fn(idP, idB.byteLength, timeMs, includeEntities ? 1 : 0),
        'stage.scrubSequence',
      );
    },
    stopSequence(id) {
      const fn = reqExport(x.ganbate_stage_stop_sequence, 'ganbate_stage_stop_sequence');
      const idB = encoder.encode(id);
      const [idP] = scratch.place(idB);
      const res = readJson<{ readonly stopped: boolean }>(
        fn(idP, idB.byteLength),
        'stage.stopSequence',
      );
      return res.stopped;
    },
    setCamera(eye, target, fovYDeg = 45, aspect = 16 / 9) {
      const fn = reqExport(x.ganbate_stage_set_camera, 'ganbate_stage_set_camera');
      readJson(
        fn(eye[0], eye[1], eye[2], target[0], target[1], target[2], fovYDeg, aspect),
        'stage.setCamera',
      );
    },
    registerAnchor(id, entityId, localOffset = [0, 0, 0]) {
      const fn = reqExport(x.ganbate_stage_register_anchor, 'ganbate_stage_register_anchor');
      const [idB, entB] = [encoder.encode(id), encoder.encode(entityId)];
      const [idP, entP] = scratch.place(idB, entB);
      readJson(
        fn(idP, idB.byteLength, entP, entB.byteLength, localOffset[0], localOffset[1], localOffset[2]),
        'stage.registerAnchor',
      );
    },
    stepFixed(steps, includeEntities = false) {
      const fn = reqExport(x.ganbate_stage_step_fixed, 'ganbate_stage_step_fixed');
      return readJson<GanbateStageTickReport>(
        fn(steps, includeEntities ? 1 : 0),
        'stage.stepFixed',
      );
    },
    advance(dtS, includeEntities = false) {
      const fn = reqExport(x.ganbate_stage_advance, 'ganbate_stage_advance');
      return readJson<GanbateStageTickReport>(fn(dtS, includeEntities ? 1 : 0), 'stage.advance');
    },
    spawnPlayer(entityId, spawnFeet) {
      const fn = reqExport(x.ganbate_stage_spawn_player, 'ganbate_stage_spawn_player');
      const idB = encoder.encode(entityId);
      const [idP] = scratch.place(idB);
      readJson(fn(idP, idB.byteLength, spawnFeet[0], spawnFeet[1], spawnFeet[2]), 'stage.spawnPlayer');
    },
    setAction(action, pressed) {
      const fn = reqExport(x.ganbate_stage_set_action, 'ganbate_stage_set_action');
      const actB = encoder.encode(action);
      const [actP] = scratch.place(actB);
      readJson(fn(actP, actB.byteLength, pressed ? 1 : 0), 'stage.setAction');
    },
    setAnalogMove(mx, mz) {
      const fn = reqExport(x.ganbate_stage_set_analog_move, 'ganbate_stage_set_analog_move');
      readJson(fn(mx, mz), 'stage.setAnalogMove');
    },
    addLookDelta(yawRad, pitchRad) {
      const fn = reqExport(x.ganbate_stage_add_look_delta, 'ganbate_stage_add_look_delta');
      readJson(fn(yawRad, pitchRad), 'stage.addLookDelta');
    },
    initOpenWorldIsland(columns = 65, rows = 65, cellSizeM = 4.0, seed = 2026) {
      const fn = reqExport(
        x.ganbate_stage_init_open_world_island,
        'ganbate_stage_init_open_world_island',
      );
      return readJson(fn(columns, rows, cellSizeM, seed), 'stage.initOpenWorldIsland');
    },
    sculptTerrain(brush, cx, cz, radiusM, strength, targetY = 0) {
      const fn = reqExport(x.ganbate_stage_sculpt_terrain, 'ganbate_stage_sculpt_terrain');
      const code = brush === 'raise' ? 0 : brush === 'lower' ? 1 : brush === 'smooth' ? 2 : 3;
      const res = readJson<{ readonly height: number }>(
        fn(code, cx, cz, radiusM, strength, targetY),
        'stage.sculptTerrain',
      );
      return res.height;
    },
    terrainHeight(tx, tz) {
      const fn = reqExport(x.ganbate_stage_terrain_height, 'ganbate_stage_terrain_height');
      return fn(tx, tz);
    },
    dispose() {
      scratch.free();
    },
  };
}

/**
 * Instantiates a headless pure-Rust `ganbate-runtime` (`StageRuntime`) from `ganbate_web.wasm`
 * without requiring a WebGPU/WebGL 2 canvas — ideal for tests, Studio tooling, and thin clients.
 */
export async function createStageRuntime({
  wasm,
  fixedDt = DEFAULT_FIXED_DT,
}: {
  readonly wasm: string | ArrayBuffer | Uint8Array | WebAssembly.Module;
  readonly fixedDt?: number;
}): Promise<GanbateStageRuntime> {
  const module =
    wasm instanceof WebAssembly.Module
      ? wasm
      : await WebAssembly.compile(
          typeof wasm === 'string'
            ? await (await fetch(wasm)).arrayBuffer()
            : (wasm as BufferSource),
        );
  const imports: WebAssembly.Imports = {};
  for (const imp of WebAssembly.Module.imports(module)) {
    ((imports[imp.module] as Record<string, WebAssembly.ImportValue> | undefined) ??
      (imports[imp.module] = {}))[imp.name] = () => 0;
  }
  const { exports } = await WebAssembly.instantiate(module, imports);
  const x = exports as unknown as GanbateWasmExports;
  const runtime = stageCalls(x, scratchFor(x));
  runtime.reset(fixedDt);
  return runtime;
}
