import { scratchFor, type WasmScratch } from './graph-solver.ts';
import type { GanbateWasmExports } from './internal-types.ts';
import type {
  GanbateSpawnPrefabRequest,
  GanbateStageAudioOutput,
  GanbateStageGpuStats,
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
    | 'ganbate_stage_sync_renderer'
    | 'ganbate_stage_clear_renderer'
    | 'ganbate_stage_trigger_audio'
    | 'ganbate_stage_spawn_vfx'
    | 'ganbate_stage_audio_sample_rate'
    | 'ganbate_stage_audio_pull_pcm'
    | 'ganbate_stage_upsert_entity'
    | 'ganbate_stage_raycast_terrain_screen'
    | 'ganbate_stage_populate_island_landmarks'
    | 'ganbate_stage_spawn_dynamic_prop'
    | 'ganbate_stage_register_synth_recipe'
    | 'ganbate_stage_synthesize_recipe'
    | 'ganbate_stage_synthesize_reverb_impulse'
    | 'ganbate_stage_pcm_copy'
    | 'ganbate_stage_eval_ballistic_burst'
    | 'ganbate_stage_eval_flutter_drift'
    | 'ganbate_stage_u32_copy'
    | 'ganbate_stage_extract_glb_mesh'
    | 'ganbate_stage_set_environment'
    | 'ganbate_stage_export_world_state'
    | 'ganbate_stage_import_world_state'
    | 'ganbate_stage_set_camera_mode'
    | 'ganbate_stage_warp_to_landmark'
    | 'ganbate_stage_guide_to_landmark'
    | 'ganbate_stage_start_camera_tour'
    | 'ganbate_stage_cancel_camera_flight'
    | 'ganbate_stage_eval_camera_path'
    | 'ganbate_stage_attach_chunk_manifest'
    | 'ganbate_stage_reconcile_chunks'
    | 'ganbate_stage_mark_chunk_loaded'
    | 'ganbate_stage_upload_chunk_gbew'
    | 'ganbate_stage_populate_island_npcs'
    | 'ganbate_stage_attach_player_model'
    | 'ganbate_stage_attach_builtin_avatar'
    | 'ganbate_stage_detach_player_model'
    | 'ganbate_stage_run_parity_scenario'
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
    syncRenderer(syncCamera = true) {
      const fn = reqExport(x.ganbate_stage_sync_renderer, 'ganbate_stage_sync_renderer');
      return readJson<GanbateStageGpuStats>(fn(syncCamera ? 1 : 0), 'stage.syncRenderer');
    },
    clearRenderer() {
      const fn = reqExport(x.ganbate_stage_clear_renderer, 'ganbate_stage_clear_renderer');
      readJson(fn(), 'stage.clearRenderer');
    },
    triggerAudio(bus, cue, gainDb = -3.0, pitchSemitones = 0.0) {
      const fn = reqExport(x.ganbate_stage_trigger_audio, 'ganbate_stage_trigger_audio');
      const [busB, cueB] = [encoder.encode(bus), encoder.encode(cue)];
      const [busP, cueP] = scratch.place(busB, cueB);
      return readJson(
        fn(busP, busB.byteLength, cueP, cueB.byteLength, gainDb, pitchSemitones),
        'stage.triggerAudio',
      );
    },
    spawnVfx(instanceId, assetId, position, scale = 1.0) {
      const fn = reqExport(x.ganbate_stage_spawn_vfx, 'ganbate_stage_spawn_vfx');
      const [instB, assetB] = [encoder.encode(instanceId), encoder.encode(assetId)];
      const [instP, assetP] = scratch.place(instB, assetB);
      readJson(
        fn(
          instP,
          instB.byteLength,
          assetP,
          assetB.byteLength,
          position[0],
          position[1],
          position[2],
          scale,
        ),
        'stage.spawnVfx',
      );
    },
    audioSampleRate() {
      const fn = reqExport(
        x.ganbate_stage_audio_sample_rate,
        'ganbate_stage_audio_sample_rate',
      );
      return fn();
    },
    pullAudioPcm(frames = 512) {
      const fn = reqExport(x.ganbate_stage_audio_pull_pcm, 'ganbate_stage_audio_pull_pcm');
      const clamped = Math.max(1, Math.min(4096, Math.trunc(frames)));
      const outPtr = scratch.reserve(clamped * 2 * 4);
      const writtenFrames = fn(outPtr, clamped);
      const out = new Float32Array(writtenFrames * 2);
      const view = new DataView(x.memory.buffer, outPtr, writtenFrames * 2 * 4);
      for (let i = 0; i < writtenFrames * 2; i++) {
        out[i] = view.getFloat32(i * 4, true);
      }
      return out;
    },
    upsertEntity(entity) {
      const fn = reqExport(x.ganbate_stage_upsert_entity, 'ganbate_stage_upsert_entity');
      const reqB = toBytes(entity);
      const [reqP] = scratch.place(reqB);
      readJson(fn(reqP, reqB.byteLength), 'stage.upsertEntity');
    },
    raycastTerrainScreen(ndcX, ndcY) {
      const fn = reqExport(
        x.ganbate_stage_raycast_terrain_screen,
        'ganbate_stage_raycast_terrain_screen',
      );
      const res = readJson<{ readonly hit: readonly [number, number, number] | null }>(
        fn(ndcX, ndcY),
        'stage.raycastTerrainScreen',
      );
      return res.hit;
    },
    populateIslandLandmarks() {
      const fn = reqExport(
        x.ganbate_stage_populate_island_landmarks,
        'ganbate_stage_populate_island_landmarks',
      );
      const res = readJson<{ readonly entities: number }>(
        fn(),
        'stage.populateIslandLandmarks',
      );
      return res.entities;
    },
    spawnDynamicProp(id, shape, position, size = 0.65, rgb = [0.74, 0.56, 0.36]) {
      const fn = reqExport(
        x.ganbate_stage_spawn_dynamic_prop,
        'ganbate_stage_spawn_dynamic_prop',
      );
      const idB = encoder.encode(id);
      const [idP] = scratch.place(idB);
      readJson(
        fn(
          idP,
          idB.byteLength,
          shape === 'sphere' ? 0 : 1,
          position[0],
          position[1],
          position[2],
          size,
          rgb[0],
          rgb[1],
          rgb[2],
        ),
        'stage.spawnDynamicProp',
      );
    },
    registerSynthRecipe(cueId, recipe) {
      const fn = reqExport(
        x.ganbate_stage_register_synth_recipe,
        'ganbate_stage_register_synth_recipe',
      );
      const idB = encoder.encode(cueId);
      const docB = toBytes(recipe);
      const [idP, docP] = scratch.place(idB, docB);
      const res = readJson<{ readonly frames: number }>(
        fn(idP, idB.byteLength, docP, docB.byteLength),
        'stage.registerSynthRecipe',
      );
      return res.frames;
    },
    synthesizeRecipe(recipe, sampleRate = 48_000, pitchRate = 1.0) {
      const synthFn = reqExport(
        x.ganbate_stage_synthesize_recipe,
        'ganbate_stage_synthesize_recipe',
      );
      const copyFn = reqExport(x.ganbate_stage_pcm_copy, 'ganbate_stage_pcm_copy');
      const docB = toBytes(recipe);
      const [docP] = scratch.place(docB);
      const frames = synthFn(docP, docB.byteLength, Math.trunc(sampleRate), pitchRate);
      if (frames <= 0) {
        throw new Error('stage.synthesizeRecipe returned 0 frames');
      }
      const totalFloats = frames * 2;
      const outPtr = scratch.reserve(totalFloats * 4);
      const written = copyFn(outPtr, totalFloats);
      const out = new Float32Array(written);
      const view = new DataView(x.memory.buffer, outPtr, written * 4);
      for (let i = 0; i < written; i++) {
        out[i] = view.getFloat32(i * 4, true);
      }
      return out;
    },
    synthesizeReverbImpulse(sampleRate = 48_000, seconds = 3.8, seed = 0x4741_4e42) {
      const irFn = reqExport(
        x.ganbate_stage_synthesize_reverb_impulse,
        'ganbate_stage_synthesize_reverb_impulse',
      );
      const copyFn = reqExport(x.ganbate_stage_pcm_copy, 'ganbate_stage_pcm_copy');
      const frames = irFn(Math.trunc(sampleRate), seconds, seed >>> 0);
      if (frames <= 0) return new Float32Array(0);
      const totalFloats = frames * 2;
      const outPtr = scratch.reserve(totalFloats * 4);
      const written = copyFn(outPtr, totalFloats);
      const out = new Float32Array(written);
      const view = new DataView(x.memory.buffer, outPtr, written * 4);
      for (let i = 0; i < written; i++) {
        out[i] = view.getFloat32(i * 4, true);
      }
      return out;
    },
    evalBallisticBurst(packedInputs, ageS, camFacing) {
      const fn = reqExport(
        x.ganbate_stage_eval_ballistic_burst,
        'ganbate_stage_eval_ballistic_burst',
      );
      const count = Math.floor(packedInputs.length / 20);
      if (count <= 0) return { alive: 0, out: new Float32Array(0) };
      const inBytes = new Uint8Array(
        packedInputs.buffer,
        packedInputs.byteOffset,
        count * 20 * 4,
      );
      const outFloats = count * 12;
      const totalBytes = inBytes.byteLength + outFloats * 4;
      const basePtr = scratch.reserve(totalBytes);
      new Uint8Array(x.memory.buffer, basePtr, inBytes.byteLength).set(inBytes);
      const outPtr = basePtr + inBytes.byteLength;
      const alive = fn(
        basePtr,
        count * 20,
        ageS,
        camFacing[0],
        camFacing[1],
        camFacing[2],
        camFacing[3],
        outPtr,
        outFloats,
      );
      const out = new Float32Array(outFloats);
      const view = new DataView(x.memory.buffer, outPtr, outFloats * 4);
      for (let i = 0; i < outFloats; i++) out[i] = view.getFloat32(i * 4, true);
      return { alive, out };
    },
    evalFlutterDrift(packedInputs, timeS, totalDurationS, fadeDurationS, groundY, drag = 2.2) {
      const fn = reqExport(x.ganbate_stage_eval_flutter_drift, 'ganbate_stage_eval_flutter_drift');
      const count = Math.floor(packedInputs.length / 13);
      if (count <= 0) return { enabled: 0, out: new Float32Array(0) };
      const inBytes = new Uint8Array(
        packedInputs.buffer,
        packedInputs.byteOffset,
        count * 13 * 4,
      );
      const outFloats = count * 11;
      const totalBytes = inBytes.byteLength + outFloats * 4;
      const basePtr = scratch.reserve(totalBytes);
      new Uint8Array(x.memory.buffer, basePtr, inBytes.byteLength).set(inBytes);
      const outPtr = basePtr + inBytes.byteLength;
      const enabled = fn(
        basePtr,
        count * 13,
        timeS,
        totalDurationS,
        fadeDurationS,
        groundY,
        drag,
        outPtr,
        outFloats,
      );
      const out = new Float32Array(outFloats);
      const view = new DataView(x.memory.buffer, outPtr, outFloats * 4);
      for (let i = 0; i < outFloats; i++) out[i] = view.getFloat32(i * 4, true);
      return { enabled, out };
    },
    extractGlbMesh(bytes) {
      const fn = reqExport(x.ganbate_stage_extract_glb_mesh, 'ganbate_stage_extract_glb_mesh');
      const copyF32 = reqExport(x.ganbate_stage_pcm_copy, 'ganbate_stage_pcm_copy');
      const copyU32 = reqExport(x.ganbate_stage_u32_copy, 'ganbate_stage_u32_copy');
      const raw = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
      const [inPtr] = scratch.place(raw);
      const meta = readJson<{
        readonly vertex_count: number;
        readonly has_normals: boolean;
        readonly has_uvs: boolean;
        readonly index_count: number;
      }>(fn(inPtr, raw.byteLength), 'stage.extractGlbMesh');
      const posFloats = meta.vertex_count * 3;
      const normFloats = meta.has_normals ? meta.vertex_count * 3 : 0;
      const uvFloats = meta.has_uvs ? meta.vertex_count * 2 : 0;
      const totalFloats = posFloats + normFloats + uvFloats;
      const f32Ptr = scratch.reserve(Math.max(4, totalFloats * 4));
      const writtenF32 = copyF32(f32Ptr, totalFloats);
      const floats = new Float32Array(writtenF32);
      const fView = new DataView(x.memory.buffer, f32Ptr, writtenF32 * 4);
      for (let i = 0; i < writtenF32; i++) floats[i] = fView.getFloat32(i * 4, true);
      const positions = floats.slice(0, posFloats);
      const normals = meta.has_normals ? floats.slice(posFloats, posFloats + normFloats) : null;
      const uvs = meta.has_uvs ? floats.slice(posFloats + normFloats, totalFloats) : null;
      const u32Ptr = scratch.reserve(Math.max(4, meta.index_count * 4));
      const writtenU32 = copyU32(u32Ptr, meta.index_count);
      const indices = new Uint32Array(writtenU32);
      const uView = new DataView(x.memory.buffer, u32Ptr, writtenU32 * 4);
      for (let i = 0; i < writtenU32; i++) indices[i] = uView.getUint32(i * 4, true);
      return { positions, normals, uvs, indices };
    },
    setEnvironment(hours, dayCycleSpeed, weather, petals) {
      const fn = reqExport(x.ganbate_stage_set_environment, 'ganbate_stage_set_environment');
      const wB = encoder.encode(weather);
      const [wP] = scratch.place(wB);
      readJson(fn(hours, dayCycleSpeed, wP, wB.byteLength, petals), 'stage.setEnvironment');
    },
    exportWorldState() {
      const fn = reqExport(x.ganbate_stage_export_world_state, 'ganbate_stage_export_world_state');
      const resultFn = reqExport(x.ganbate_stage_result, 'ganbate_stage_result');
      const len = fn();
      const out = scratch.reserve(Math.max(len, 4));
      resultFn(out, len);
      const text = decoder.decode(new Uint8Array(x.memory.buffer, out, len));
      const parsed = JSON.parse(text) as { readonly error?: string };
      if (parsed.error) throw new Error(`stage.exportWorldState: ${parsed.error}`);
      return text;
    },
    importWorldState(doc) {
      const fn = reqExport(x.ganbate_stage_import_world_state, 'ganbate_stage_import_world_state');
      const docB = toBytes(doc);
      const [docP] = scratch.place(docB);
      const res = readJson<{ readonly applied_deltas: number }>(
        fn(docP, docB.byteLength),
        'stage.importWorldState',
      );
      return res.applied_deltas;
    },
    setCameraMode(mode) {
      const fn = reqExport(x.ganbate_stage_set_camera_mode, 'ganbate_stage_set_camera_mode');
      const modeB = encoder.encode(mode);
      const [modeP] = scratch.place(modeB);
      const res = readJson<{ readonly camera_mode: string }>(
        fn(modeP, modeB.byteLength),
        'stage.setCameraMode',
      );
      return res.camera_mode;
    },
    warpToLandmark(landmarkId) {
      const fn = reqExport(x.ganbate_stage_warp_to_landmark, 'ganbate_stage_warp_to_landmark');
      const idB = encoder.encode(landmarkId);
      const [idP] = scratch.place(idB);
      const res = readJson<{ readonly feet: readonly [number, number, number] }>(
        fn(idP, idB.byteLength),
        'stage.warpToLandmark',
      );
      return res.feet;
    },
    guideToLandmark(landmarkId = 'next') {
      const fn = reqExport(x.ganbate_stage_guide_to_landmark, 'ganbate_stage_guide_to_landmark');
      const idB = encoder.encode(landmarkId);
      const [idP] = scratch.place(idB);
      return readJson<{
        readonly waypoints: readonly (readonly [number, number, number])[];
        readonly total_length_m: number;
        readonly nodes_expanded: number;
      }>(fn(idP, idB.byteLength), 'stage.guideToLandmark');
    },
    startCameraTour(durationS = 14) {
      const fn = reqExport(x.ganbate_stage_start_camera_tour, 'ganbate_stage_start_camera_tour');
      return readJson<{ readonly stops: number; readonly active: boolean }>(
        fn(durationS),
        'stage.startCameraTour',
      );
    },
    cancelCameraFlight() {
      const fn = reqExport(
        x.ganbate_stage_cancel_camera_flight,
        'ganbate_stage_cancel_camera_flight',
      );
      readJson(fn(), 'stage.cancelCameraFlight');
    },
    evalCameraPath(stops, progress, aspect = 16 / 9) {
      const fn = reqExport(x.ganbate_stage_eval_camera_path, 'ganbate_stage_eval_camera_path');
      const stopsB = encoder.encode(JSON.stringify(stops));
      const [stopsP] = scratch.place(stopsB);
      return readJson<{
        readonly eye: readonly [number, number, number];
        readonly target: readonly [number, number, number];
        readonly fov_y_deg: number;
      }>(fn(stopsP, stopsB.byteLength, progress, aspect), 'stage.evalCameraPath');
    },
    attachChunkManifest(manifest, maxResidentBytes = 32 * 1024 * 1024) {
      const fn = reqExport(
        x.ganbate_stage_attach_chunk_manifest,
        'ganbate_stage_attach_chunk_manifest',
      );
      const docB = toBytes(manifest);
      const [docP] = scratch.place(docB);
      return readJson(
        fn(docP, docB.byteLength, maxResidentBytes >>> 0),
        'stage.attachChunkManifest',
      );
    },
    reconcileChunks() {
      const fn = reqExport(x.ganbate_stage_reconcile_chunks, 'ganbate_stage_reconcile_chunks');
      return readJson(fn(), 'stage.reconcileChunks');
    },
    markChunkLoaded(cx, cz, tier, byteLength, payloadHashHex = '0') {
      const fn = reqExport(x.ganbate_stage_mark_chunk_loaded, 'ganbate_stage_mark_chunk_loaded');
      const clean = payloadHashHex.replace(/^0x/i, '') || '0';
      const v = BigInt(`0x${clean}`);
      const lo = Number(v & 0xffff_ffffn) >>> 0;
      const hi = Number((v >> 32n) & 0xffff_ffffn) >>> 0;
      return readJson(
        fn(cx | 0, cz | 0, tier === 'active_full' ? 0 : 1, byteLength >>> 0, lo, hi),
        'stage.markChunkLoaded',
      );
    },
    uploadChunkGbew(cx, cz, tier, bytes, payloadHashHex = '0') {
      const fn = reqExport(x.ganbate_stage_upload_chunk_gbew, 'ganbate_stage_upload_chunk_gbew');
      const raw = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
      const [ptr] = scratch.place(raw);
      const clean = payloadHashHex.replace(/^0x/i, '') || '0';
      const v = BigInt(`0x${clean}`);
      const lo = Number(v & 0xffff_ffffn) >>> 0;
      const hi = Number((v >> 32n) & 0xffff_ffffn) >>> 0;
      return readJson(
        fn(cx | 0, cz | 0, tier === 'active_full' ? 0 : 1, ptr, raw.byteLength, lo, hi),
        'stage.uploadChunkGbew',
      );
    },
    populateIslandNpcs() {
      const fn = reqExport(
        x.ganbate_stage_populate_island_npcs,
        'ganbate_stage_populate_island_npcs',
      );
      const res = readJson<{ readonly walkers: number }>(fn(), 'stage.populateIslandNpcs');
      return res.walkers;
    },
    attachPlayerModel(modelId, scale = 1, yawOffsetDeg = 0) {
      const fn = reqExport(
        x.ganbate_stage_attach_player_model,
        'ganbate_stage_attach_player_model',
      );
      return readJson(fn(modelId >>> 0, scale, yawOffsetDeg), 'stage.attachPlayerModel');
    },
    attachBuiltinAvatar() {
      const fn = reqExport(
        x.ganbate_stage_attach_builtin_avatar,
        'ganbate_stage_attach_builtin_avatar',
      );
      return readJson(fn(), 'stage.attachBuiltinAvatar');
    },
    detachPlayerModel() {
      const fn = reqExport(
        x.ganbate_stage_detach_player_model,
        'ganbate_stage_detach_player_model',
      );
      readJson(fn(), 'stage.detachPlayerModel');
    },
    runParityScenario() {
      const fn = reqExport(
        x.ganbate_stage_run_parity_scenario,
        'ganbate_stage_run_parity_scenario',
      );
      return readJson(fn(), 'stage.runParityScenario');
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

/**
 * Streams live stereo `f32` PCM blocks mixed by `ganbate-audio`'s pure-Rust `VoicePool`
 * straight into browser WebAudio (`AudioContext` + scheduled `AudioBufferSourceNode` blocks,
 * zero external JS DSP dependencies).
 */
export function createStageAudioOutput(
  stage: Pick<GanbateStageRuntime, 'audioSampleRate' | 'pullAudioPcm'>,
  options?: { readonly blockFrames?: number; readonly gain?: number },
): GanbateStageAudioOutput {
  const sampleRate = Math.max(8_000, stage.audioSampleRate());
  const blockFrames = Math.max(256, Math.min(4096, Math.trunc(options?.blockFrames ?? 1024)));
  const AudioCtor = (
    globalThis as unknown as {
      AudioContext?: typeof AudioContext;
      webkitAudioContext?: typeof AudioContext;
    }
  ).AudioContext ??
    (globalThis as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;

  let ctx: AudioContext | null = null;
  let gainNode: GainNode | null = null;
  let timer: ReturnType<typeof setInterval> | null = null;
  let nextTime = 0;
  let disposed = false;

  const pump = () => {
    if (disposed || !ctx || !gainNode || ctx.state !== 'running') return;
    const lookaheadS = (blockFrames / sampleRate) * 2.5;
    if (nextTime < ctx.currentTime) nextTime = ctx.currentTime + 0.02;
    while (nextTime < ctx.currentTime + lookaheadS) {
      const interleaved = stage.pullAudioPcm(blockFrames);
      const frames = Math.floor(interleaved.length / 2);
      if (frames <= 0) break;
      let peak = 0;
      for (let i = 0; i < interleaved.length; i++) {
        const a = Math.abs(interleaved[i] ?? 0);
        if (a > peak) peak = a;
      }
      const dur = frames / sampleRate;
      if (peak > 1e-5) {
        const buf = ctx.createBuffer(2, frames, sampleRate);
        const left = buf.getChannelData(0);
        const right = buf.getChannelData(1);
        for (let i = 0; i < frames; i++) {
          left[i] = interleaved[i * 2] ?? 0;
          right[i] = interleaved[i * 2 + 1] ?? 0;
        }
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(gainNode);
        src.start(nextTime);
      }
      nextTime += dur;
    }
  };

  return {
    async resume() {
      if (disposed || !AudioCtor) return;
      if (!ctx) {
        ctx = new AudioCtor({ sampleRate });
        gainNode = ctx.createGain();
        gainNode.gain.value = options?.gain ?? 0.85;
        gainNode.connect(ctx.destination);
      }
      if (ctx.state !== 'running') {
        await ctx.resume();
      }
      if (!timer) {
        const intervalMs = Math.max(12, Math.floor(((blockFrames / sampleRate) * 1000) * 0.5));
        timer = setInterval(pump, intervalMs);
      }
      pump();
    },
    isRunning() {
      return !disposed && ctx?.state === 'running';
    },
    dispose() {
      disposed = true;
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
      if (ctx) {
        void ctx.close().catch(() => {});
        ctx = null;
        gainNode = null;
      }
    },
  };
}
