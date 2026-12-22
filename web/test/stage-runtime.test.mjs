import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { createStageRuntime } from '../dist/ganbate.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_PATH = path.resolve(
  __dirname,
  '../../target/wasm32-unknown-unknown/release/ganbate_web.wasm',
);
const NATIVE_PLAYER_CANDIDATES = [
  path.resolve(__dirname, '../../target/release/ganbate-player'),
  path.resolve(__dirname, '../../target/debug/ganbate-player'),
];

const NATIVE_X86_64_M1_HASH = 'a888718b4e1a8594';

const SAMPLE_PREFAB = {
  ganbate: 'prefab',
  version: 1,
  id: 'prefab_beacon',
  name: 'BeaconRig',
  entities: {
    root: {
      name: 'BeaconRoot',
      order: 'V',
      components: {
        transform: { translation: [0, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] },
      },
    },
    lamp: {
      name: 'BeaconLamp',
      parent: 'root',
      order: 'V',
      components: {
        transform: { translation: [0, 2.0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] },
        anchor: { id: 'beacon_label', offset: [0, 0.5, 0] },
      },
    },
  },
};

const SAMPLE_VFX = {
  budgetMaxParticles: 128,
  durationS: 2,
  emitters: [
    {
      angularVelocityDeg: [-140, 140],
      blendMode: 'additive',
      bursts: [],
      colorOverLife: [
        { rgba: [1, 0.92, 0.58, 0], t: 0 },
        { rgba: [1, 0.78, 0.32, 0.95], t: 0.1 },
        { rgba: [0.96, 0.38, 0.12, 0.7], t: 0.7 },
        { rgba: [0.55, 0.12, 0.04, 0], t: 1 },
      ],
      curlNoise: { amplitude: 0.75, frequency: 1.35, scrollSpeed: 0.8 },
      direction: [0, 1, 0],
      drag: 0.4,
      enabled: true,
      gravity: [0, 0.45, 0],
      id: 'ember_updraft',
      initialRotationDeg: [0, 360],
      lifetimeS: [1.6, 3],
      maxParticles: 96,
      offset: [0, 0, 0],
      shape: { kind: 'disc', radius: 0.35 },
      sizeBase: [0.012, 0.026],
      sizeOverLife: [
        { t: 0, value: 0.5 },
        { t: 0.25, value: 1 },
        { t: 1, value: 0 },
      ],
      spawnRate: 22,
      speed: [0.45, 1.15],
    },
  ],
  id: 'ember_fx',
  looping: false,
  name: 'Ember',
  schema: 'ganbate.vfx/1',
  seed: 42,
  warmupS: 0,
};

const SAMPLE_SEQUENCE = {
  durationMs: 1000,
  fps: 60,
  looping: false,
  markers: [],
  name: 'IntroSweep',
  schema: 'ganbate.sequence/1',
  tracks: [
    {
      id: 'cam',
      kind: 'camera',
      label: 'MainCam',
      muted: false,
      sections: [
        {
          curve: { type: 'smoothstep' },
          endMs: 1000,
          fovFrom: 45,
          fovTo: 40,
          fromEye: [0, 3, 10],
          fromTarget: [0, 1.5, 0],
          id: 'c1',
          startMs: 0,
          toEye: [4, 3.5, 8],
          toTarget: [1, 1.5, 0],
          view: 'hero',
        },
      ],
    },
    {
      id: 'move_root',
      kind: 'transform',
      label: 'BeaconSlide',
      muted: false,
      sections: [
        {
          arcLift: 0.5,
          curve: { type: 'easeOutQuart' },
          endMs: 1000,
          fromEulerDeg: [0, 0, 0],
          fromPos: [0, 0, 0],
          fromScale: [1, 1, 1],
          id: 't1',
          startMs: 0,
          toEulerDeg: [0, 90, 0],
          toPos: [2, 0, -1],
          toScale: [1, 1, 1],
        },
      ],
      target: 'beacon_a',
    },
    {
      id: 'anim',
      kind: 'skeletal',
      label: 'RigIdle',
      muted: false,
      sections: [
        {
          blendInMs: 100,
          blendOutMs: 100,
          clip: 'idle_pulse',
          clipOffsetS: 0,
          endMs: 1000,
          id: 's1',
          speed: 1,
          startMs: 0,
          weight: 1,
        },
      ],
      target: 'beacon_a',
    },
    {
      id: 'vfx_t',
      kind: 'vfx',
      label: 'Sparks',
      muted: false,
      target: 'beacon_a',
      triggers: [
        {
          atMs: 0,
          burstMultiplier: 1,
          durationMs: 1000,
          effect: 'ember_fx',
          id: 'v1',
          scale: 1,
        },
      ],
    },
    {
      bus: 'sfx',
      id: 'aud_t',
      kind: 'audio',
      label: 'Chime',
      muted: false,
      triggers: [
        {
          atMs: 50,
          cue: 'beacon_chime',
          gainDb: -3,
          id: 'a1',
          pitchSemitones: 0,
        },
      ],
    },
  ],
};

test('ganbate-runtime WASM matches Native x86_64 64-bit state_hash bit-for-bit across prefabs, sequencer, VFX, audio & anchors', async (t) => {
  if (!existsSync(WASM_PATH)) {
    t.skip(`compiled ganbate_web.wasm not found at ${WASM_PATH}`);
    return;
  }

  const wasmBytes = readFileSync(WASM_PATH);
  const stage = await createStageRuntime({ wasm: wasmBytes });
  try {
    stage.registerPrefab('prefab_beacon', SAMPLE_PREFAB);
    const spawned = stage.spawnPrefab({ prefab: 'prefab_beacon', instance_id: 'beacon_a' });
    assert.equal(spawned.length, 2);

    stage.registerVfx(SAMPLE_VFX);
    stage.registerSequence('intro', SAMPLE_SEQUENCE);
    stage.playSequence('intro', 1.0);

    const r1 = stage.stepFixed(40, false);
    const r2 = stage.stepFixed(40, true);

    assert.equal(r2.total_steps, 80);
    assert.equal(
      r2.state_hash,
      NATIVE_X86_64_M1_HASH,
      `WASM state_hash (${r2.state_hash}) must match Native x86_64 (${NATIVE_X86_64_M1_HASH})`,
    );

    assert.equal(r1.vfx.fired_bursts.length + r2.vfx.fired_bursts.length, 1);
    assert.equal(r1.audio.fired_cues.length + r2.audio.fired_cues.length, 1);
    assert.ok(r2.vfx.active_particles > 0);
    assert.equal(r2.skeletal.length, 1);
    assert.equal(r2.skeletal[0].clip, 'idle_pulse');
    assert.equal(r2.anchors.length, 1);
    assert.equal(r2.anchors[0].id, 'beacon_label');
    assert.equal(r2.anchors[0].visible, true);
    assert.ok(r2.anchors[0].depth > 0);
    assert.equal(r2.entities?.length, 2);

    // Scrubbing must not re-fire past audio/VFX cues.
    const scrubbed = stage.scrubSequence('intro', 500, false);
    assert.equal(scrubbed.audio.fired_cues.length, 0);
    assert.equal(scrubbed.vfx.fired_bursts.length, 0);

    // Despawning root cleans up the entire derived prefab subtree.
    assert.equal(stage.despawn('beacon_a'), 2);
  } finally {
    stage.dispose();
  }
});

test('ganbate-runtime WASM runs M2-M4 playable character on open-world Shape::Heightfield with cell streaming & terrain sculpting', async (t) => {
  if (!existsSync(WASM_PATH)) {
    t.skip(`compiled ganbate_web.wasm not found at ${WASM_PATH}`);
    return;
  }

  const wasmBytes = readFileSync(WASM_PATH);
  const stage = await createStageRuntime({ wasm: wasmBytes });
  try {
    const init = stage.initOpenWorldIsland(65, 65, 4.0, 2026);
    assert.equal(init.active_full_cells, 9);
    assert.ok(init.hlod_proxy_cells > 0);
    assert.ok(init.resident_foliage > 20);

    const plateauY = stage.terrainHeight(0, 0);
    assert.ok(Math.abs(plateauY - 2.0) < 0.05, `expected y=2.0 courtyard plateau, got ${plateauY}`);

    // Sculpt a hillside ridge live in WASM and verify height update.
    const beforeH = stage.terrainHeight(32, -24);
    const afterH = stage.sculptTerrain('raise', 32, -24, 12, 4.5);
    assert.ok(afterH > beforeH + 3.5);

    // Spawn playable character on heightfield, settle, then sprint & jump.
    stage.spawnPlayer('player', [0, 2.35, 0]);
    const settled = stage.stepFixed(48, false);
    assert.equal(settled.character?.grounded, true);
    assert.equal(settled.character?.anim_state, 'idle');

    stage.setAction('move_forward', true);
    stage.setAction('sprint', true);
    stage.stepFixed(64, false);
    const running = stage.stepFixed(48, false);
    assert.ok((running.character?.horizontal_speed ?? 0) > 5.8);
    assert.equal(running.character?.anim_state, 'run');
    assert.ok((running.character?.feet[2] ?? 0) < -2.0);
    assert.equal(running.streaming?.active_full_cells, 9);

    stage.setAction('jump', true);
    const jumping = stage.stepFixed(20, false);
    assert.equal(jumping.character?.grounded, false);
    assert.equal(jumping.character?.anim_state, 'airborne');

    // Trigger a live spatial audio cue & pull real stereo f32 PCM mixed by ganbate-audio in WASM.
    const sr = stage.audioSampleRate();
    assert.ok(sr >= 22050 && sr <= 96000, `expected valid audio sample rate, got ${sr}`);
    // Drain any buffered locomotion footsteps/whooshes, then verify fresh triggered stereo PCM.
    stage.pullAudioPcm(4096);
    const trig = stage.triggerAudio('sfx', 'footstep_stone', -2.0, 0.0);
    assert.equal(trig.active, true);
    const pcm = stage.pullAudioPcm(512);
    assert.equal(pcm.length, 1024);
    let maxAmp = 0;
    for (let i = 0; i < pcm.length; i++) {
      const a = Math.abs(pcm[i]);
      if (a > maxAmp) maxAmp = a;
    }
    assert.ok(maxAmp > 0.01, `expected non-silent Rust-mixed stereo PCM, got peak ${maxAmp}`);

    // Populate architectural landmarks, cast a terrain screen ray, and drop a dynamic 160 Hz boulder.
    const landmarkCount = stage.populateIslandLandmarks();
    assert.ok(landmarkCount >= 16, `expected >= 16 island landmark entities, got ${landmarkCount}`);
    stage.setCamera([0, 8, 12], [0, 2, -6], 46, 16 / 9);
    const hit = stage.raycastTerrainScreen(0, 0);
    assert.ok(hit !== null && Math.abs(hit[1] - stage.terrainHeight(hit[0], hit[2])) < 0.25);

    stage.spawnDynamicProp('boulder_1', 'sphere', [0, 7.0, 0], 0.6, [0.5, 0.52, 0.56]);
    stage.stepFixed(64, false);
    stage.stepFixed(64, false);
    const fell = stage.stepFixed(64, true);
    const boulderEnt = fell.entities?.find((e) => e.id === 'boulder_1');
    assert.ok(boulderEnt, 'dynamic boulder entity should exist in StageWorld');
    assert.ok(
      boulderEnt.world_matrix[13] < 3.6 && boulderEnt.world_matrix[13] > 1.8,
      `dynamic boulder should land on y=2.0 terrain plateau, got y=${boulderEnt.world_matrix[13]}`,
    );

    // Pure-Rust declarative procedural audio synth & stereo reverb impulse via WASM.
    const synthFrames = stage.registerSynthRecipe('ui_chime', {
      seed: 1337,
      voices: [
        { kind: 'noise', at: 0, duration: 0.025, peak: 0.25, filterType: 'bandpass', cutoff: 2400, cutoffEnd: 900, q: 2.0 },
        { kind: 'pair', type: 'triangle', from: 660, to: 990, at: 0.01, duration: 0.14, peak: 0.35, spread: 8 },
      ],
    });
    assert.ok(synthFrames > 6000, `expected >6000 frames synthesized, got ${synthFrames}`);
    const synthPcm = stage.synthesizeRecipe(
      {
        seed: 7,
        voices: [
          { kind: 'tone', type: 'sine', from: 220, to: 110, at: 0, duration: 0.1, peak: 0.4 },
        ],
      },
      24_000,
      1.0,
    );
    assert.ok(synthPcm.length >= 4800, `expected stereo PCM length >= 4800, got ${synthPcm.length}`);
    let synthPeak = 0;
    for (let i = 0; i < synthPcm.length; i++) {
      const a = Math.abs(synthPcm[i]);
      if (a > synthPeak) synthPeak = a;
    }
    assert.ok(synthPeak > 0.15 && synthPeak <= 1.0, `expected audible synth peak, got ${synthPeak}`);
    const irPcm = stage.synthesizeReverbImpulse(24_000, 0.5, 42);
    assert.equal(irPcm.length, 24_000);
    assert.ok((fell.physics_impacts ?? 0) >= 1, 'expected boulder impact counter >= 1');
    assert.ok(fell.landmarks && fell.landmarks.total >= 3, 'expected landmark status in tick report');

    // Pure-Rust packed ballistic & flutter particle batch evaluation via WASM.
    const burst = stage.evalBallisticBurst(
      new Float32Array([
        0, 0.5, 0, // from
        1, 2, -0.5, // vel
        0, -1, 0, // gravity
        1.2, // life
        1, 0.9, 0.5, 1, // start rgba
        0.8, 0.3, 0.1, 0, // dead rgba
        0.2, 2.0, // angle, spin
      ]),
      0.5,
      [0, 0, 0, 1],
    );
    assert.equal(burst.alive, 1);
    assert.equal(burst.out.length, 12);
    assert.ok(Math.abs(burst.out[0] - 0.5) < 1e-4 && Math.abs(burst.out[1] - 1.375) < 1e-4);

    const flutter = stage.evalFlutterDrift(
      new Float32Array([0, 2, 0, 1.5, 4, -1, 0.2, -1, -0.2, 0.05, 0.4, 0.25, 0.6]),
      0.4,
      2.8,
      0.7,
      0.02,
      2.2,
    );
    assert.equal(flutter.enabled, 1);
    assert.equal(flutter.out.length, 11);
    assert.ok(flutter.out[1] >= 0.02);

    // Atmosphere time-of-day cycle + deterministic open-world save/load snapshot in WASM.
    stage.setEnvironment(17.5, 0.5, 'mist', 0.2);
    const envStep = stage.stepFixed(64, false);
    assert.ok(envStep.env && Math.abs(envStep.env.time_of_day_hours - 17.7) < 0.02);
    assert.equal(envStep.env.weather, 'mist');
    const savedJson = stage.exportWorldState();
    assert.ok(savedJson.includes('"mist"'));
    stage.sculptTerrain('lower', 32, -24, 12, 8.0);
    const restoredDeltas = stage.importWorldState(savedJson);
    assert.ok(restoredDeltas > 0);
    assert.ok(Math.abs(stage.terrainHeight(32, -24) - afterH) < 0.05);

    // Pure-Rust GLB first-node TRS mesh extraction via WASM.
    const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const nrm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const uv = new Float32Array([0, 0, 1, 0, 0, 1]);
    const idx = new Uint16Array([0, 1, 2, 0]);
    const bin = new Uint8Array(pos.byteLength + nrm.byteLength + uv.byteLength + idx.byteLength);
    bin.set(new Uint8Array(pos.buffer), 0);
    bin.set(new Uint8Array(nrm.buffer), 36);
    bin.set(new Uint8Array(uv.buffer), 72);
    bin.set(new Uint8Array(idx.buffer), 96);
    const s = Math.SQRT1_2;
    const gltf = JSON.stringify({
      asset: { version: '2.0' },
      buffers: [{ byteLength: bin.byteLength }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: 36 },
        { buffer: 0, byteOffset: 36, byteLength: 36 },
        { buffer: 0, byteOffset: 72, byteLength: 24 },
        { buffer: 0, byteOffset: 96, byteLength: 8 },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
        { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
        { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
        { bufferView: 3, componentType: 5123, count: 3, type: 'SCALAR' },
      ],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3 }] }],
      nodes: [{ name: 'root' }, { name: 'prop', mesh: 0, translation: [0, 1, 0], rotation: [0, s, 0, s], scale: [2, 1, 1] }],
    });
    const jRaw = new TextEncoder().encode(gltf);
    const jPad = (jRaw.byteLength + 3) & ~3;
    const glb = new Uint8Array(12 + 8 + jPad + 8 + bin.byteLength);
    const dv = new DataView(glb.buffer);
    dv.setUint32(0, 0x46546c67, true);
    dv.setUint32(4, 2, true);
    dv.setUint32(8, glb.byteLength, true);
    dv.setUint32(12, jPad, true);
    dv.setUint32(16, 0x4e4f534a, true);
    glb.set(jRaw, 20);
    for (let k = jRaw.byteLength; k < jPad; k++) glb[20 + k] = 0x20;
    const bOff = 20 + jPad;
    dv.setUint32(bOff, bin.byteLength, true);
    dv.setUint32(bOff + 4, 0x004e4942, true);
    glb.set(bin, bOff + 8);
    const extracted = stage.extractGlbMesh(glb);
    assert.ok(Math.abs(extracted.positions[3] - 0) < 1e-4 && Math.abs(extracted.positions[4] - 1) < 1e-4 && Math.abs(extracted.positions[5] + 2) < 1e-4);
    assert.ok(extracted.normals && Math.abs(extracted.normals[0] - 1) < 1e-4);
    assert.deepEqual([...(extracted.uvs ?? [])], [0, 0, 1, 0, 0, 1]);
    assert.deepEqual([...extracted.indices], [0, 1, 2]);

    // Camera modes & landmark fast-travel warp via WASM.
    assert.equal(stage.setCameraMode('aerial_overlook'), 'aerial_overlook');
    const aerialTick = stage.stepFixed(2, false);
    assert.equal(aerialTick.camera_mode, 'aerial_overlook');
    assert.equal(stage.setCameraMode('third_person'), 'third_person');
    const warpedFeet = stage.warpToLandmark('harbor_pier');
    assert.ok(warpedFeet[2] > 20, `expected harbor pier warp Z>20, got ${warpedFeet[2]}`);

    // Pure-Rust slope/water-aware A* terrain pathfinding & luminous guide beacons via WASM.
    const guide = stage.guideToLandmark('overlook_monolith');
    assert.ok(guide.waypoints.length >= 2 && guide.total_length_m > 20 && guide.nodes_expanded >= 5);

    // Pure-Rust Catmull-Rom camera rail & landmark cinematic aerial tour via WASM.
    const railMid = stage.evalCameraPath(
      [
        { eye: [0, 2, 10], target: [0, 1, 0], fov_y_deg: 46 },
        { eye: [10, 8, 2], target: [0, 2, -4], fov_y_deg: 54 },
        { eye: [-6, 12, -8], target: [0, 1, 0], fov_y_deg: 48 },
      ],
      0.5,
      16 / 9,
    );
    assert.ok(Math.abs(railMid.eye[0] - 10) < 1e-3 && Math.abs(railMid.fov_y_deg - 54) < 1e-3);
    // Release held movement actions, launch cinematic aerial tour, verify elevated eye & move-cancel.
    stage.setAction('move_forward', false);
    stage.setAction('sprint', false);
    stage.setAction('jump', false);
    const tour = stage.startCameraTour(4);
    assert.ok(tour.active && tour.stops >= 5);
    for (let i = 0; i < 4; i++) stage.stepFixed(64, false);
    const tourTick = stage.stepFixed(64, false);
    assert.ok(tourTick.camera.eye[1] > 9.0, `expected aerial tour eye Y>9, got ${tourTick.camera.eye[1]}`);
    stage.cancelCameraFlight();
  } finally {
    stage.dispose();
  }
});

test('ganbate-runtime WASM streams cooked multi-cell .gbew chunk manifests with LOD hysteresis & budget eviction', async (t) => {
  if (!existsSync(WASM_PATH)) {
    t.skip(`compiled ganbate_web.wasm not found at ${WASM_PATH}`);
    return;
  }

  const wasmBytes = readFileSync(WASM_PATH);
  const stage = await createStageRuntime({ wasm: wasmBytes });
  try {
    const manifest = {
      schema: 'ganbate.world-manifest/1',
      worldId: 'test_archipelago',
      cellSizeM: 64,
      activeRadiusM: 96,
      hlodRadiusM: 220,
      hysteresisM: 12,
      chunks: [
        {
          cx: 0,
          cz: 0,
          boundsMin: [0, -4, 0],
          boundsMax: [64, 32, 64],
          activeLod: { url: 'chunks/c_0_0.gbew', byteOffset: 0, byteLength: 160000, contentHash: '1111aaaa' },
          hlodLod: { url: 'chunks/c_0_0.hlod.gbew', byteOffset: 160000, byteLength: 32000, contentHash: '1111bbbb' },
        },
        {
          cx: 1,
          cz: 0,
          boundsMin: [64, -4, 0],
          boundsMax: [128, 32, 64],
          activeLod: { url: 'chunks/c_1_0.gbew', byteOffset: 192000, byteLength: 160000, contentHash: '2222aaaa' },
          hlodLod: { url: 'chunks/c_1_0.hlod.gbew', byteOffset: 352000, byteLength: 32000, contentHash: '2222bbbb' },
        },
        {
          cx: 2,
          cz: 1,
          boundsMin: [128, -4, 64],
          boundsMax: [192, 32, 128],
          activeLod: { url: 'chunks/c_2_1.gbew', byteOffset: 384000, byteLength: 160000, contentHash: '3333aaaa' },
          hlodLod: { url: 'chunks/c_2_1.hlod.gbew', byteOffset: 544000, byteLength: 32000, contentHash: '3333bbbb' },
        },
      ],
    };

    stage.setCamera([32, 10, 32], [32, 0, 0], 46, 16 / 9);
    const diff0 = stage.attachChunkManifest(manifest, 300_000);
    assert.equal(diff0.load.length, 3);
    assert.equal(diff0.load[0].cx, 0);
    assert.equal(diff0.load[0].cz, 0);
    assert.equal(diff0.load[0].tier, 'active_full');
    assert.equal(diff0.load[2].tier, 'hlod_proxy');

    const m0 = stage.markChunkLoaded(0, 0, 'active_full', 160_000, '1111aaaa');
    assert.equal(m0.ok, true);
    assert.equal(m0.resident_count, 1);

    const m1 = stage.markChunkLoaded(1, 0, 'active_full', 160_000, '2222aaaa');
    assert.equal(m1.ok, true);
    // Hard 300 KB cap must evict the older/farther chunk so total stays <= 300 KB.
    assert.ok(m1.resident_bytes <= 300_000, `expected <= 300000 bytes, got ${m1.resident_bytes}`);

    const diff1 = stage.reconcileChunks();
    assert.equal(diff1.manifest_hash, diff0.manifest_hash);
  } finally {
    stage.dispose();
  }
});

test('ganbate-runtime WASM spawns terrain-following NPC patrol walkers and verifies cooked .gbew chunks', async (t) => {
  if (!existsSync(WASM_PATH)) {
    t.skip(`compiled ganbate_web.wasm not found at ${WASM_PATH}`);
    return;
  }

  const wasmBytes = readFileSync(WASM_PATH);
  const stage = await createStageRuntime({ wasm: wasmBytes });
  try {
    stage.initOpenWorldIsland(33, 33, 4, 2026);
    stage.populateIslandLandmarks();
    const walkers = stage.populateIslandNpcs();
    assert.equal(walkers, 3);
    const t0 = stage.stepFixed(8, true);
    const t1 = stage.stepFixed(80, true);
    const scout0 = t0.entities?.find((e) => e.id === 'npc_scout_courtyard');
    const scout1 = t1.entities?.find((e) => e.id === 'npc_scout_courtyard');
    assert.ok(scout0 && scout1, 'NPC patrol walker entity should be present in stage snapshot');
    const dist = Math.hypot(
      scout1.world_pos[0] - scout0.world_pos[0],
      scout1.world_pos[2] - scout0.world_pos[2],
    );
    assert.ok(dist > 0.3, `expected NPC scout to patrol smoothly across terrain, moved ${dist}`);

    // Invalid .gbew bytes must fail integrity/decode cleanly without panicking.
    assert.throws(() => {
      stage.uploadChunkGbew(0, 0, 'active_full', new Uint8Array([1, 2, 3, 4]), 'deadbeef');
    }, /integrity mismatch|gbew/i);
  } finally {
    stage.dispose();
  }
});

test('Native x86_64 ganbate-player --verify-parity matches browser ganbate_web.wasm 64-bit state_hash bit-for-bit', async (t) => {
  if (!existsSync(WASM_PATH)) {
    t.skip(`compiled ganbate_web.wasm not found at ${WASM_PATH}`);
    return;
  }
  const nativeBin = NATIVE_PLAYER_CANDIDATES.find((p) => existsSync(p));
  if (!nativeBin) {
    t.skip('compiled native ganbate-player binary not found in target/{release,debug}');
    return;
  }

  const nativeStdout = execFileSync(nativeBin, ['--verify-parity'], {
    encoding: 'utf8',
    timeout: 30_000,
  }).trim();
  const nativeReport = JSON.parse(nativeStdout);

  const wasmBytes = readFileSync(WASM_PATH);
  const stage = await createStageRuntime({ wasm: wasmBytes });
  try {
    const wasmReport = stage.runParityScenario();
    assert.equal(wasmReport.total_steps, 128);
    assert.equal(
      wasmReport.state_hash,
      nativeReport.state_hash,
      `WASM state_hash (${wasmReport.state_hash}) must match Native x86_64 ganbate-player (${nativeReport.state_hash}) bit-for-bit`,
    );
    assert.equal(wasmReport.physics_hash, nativeReport.physics_hash);
    assert.equal(wasmReport.chunk_manifest_hash, nativeReport.chunk_manifest_hash);
    assert.equal(wasmReport.resident_chunks, nativeReport.resident_chunks);
    assert.equal(wasmReport.resident_chunk_bytes, nativeReport.resident_chunk_bytes);
    assert.equal(wasmReport.active_full_cells, nativeReport.active_full_cells);
    assert.equal(wasmReport.hlod_proxy_cells, nativeReport.hlod_proxy_cells);
    assert.equal(wasmReport.nav_waypoints, nativeReport.nav_waypoints);
    assert.equal(wasmReport.landmarks_total, nativeReport.landmarks_total);
    assert.equal(wasmReport.physics_impacts, nativeReport.physics_impacts);
  } finally {
    stage.dispose();
  }
});
