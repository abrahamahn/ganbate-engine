//! Minimal standalone player. The example scene is also used by the offscreen oracle.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[path = "../../examples/common/gallery.rs"]
mod demo;

#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use ganbate_engine::cli::{Args, load_world};
    use std::path::Path;

    let mut args = Args::from_env();
    let (mut limit, mut scene_path) = (None, None);
    let mut look_path: Option<String> = None;
    let mut high = false;
    let mut open_world_mode = false;
    let mut verify_parity = false;
    let mut player_glb: Option<String> = None;
    let mut size = (1600u32, 900u32);
    while let Some(flag) = args.next_arg() {
        match flag.as_str() {
            "--look" => look_path = Some(args.value(&flag)?),
            "--high" => high = true,
            "--open-world" => open_world_mode = true,
            "--verify-parity" => verify_parity = true,
            "--player-glb" => player_glb = Some(args.value(&flag)?),
            "--size" => size = args.size_wxh(&flag)?,
            "--frames" => {
                let n = args.parsed::<u64>(&flag)?;
                if n == 0 {
                    return Err("frame count must be positive".into());
                }
                limit = Some(n);
            }
            "--scene" => scene_path = Some(args.value(&flag)?),
            "--help" => {
                println!(
                    "ganbate-player [--open-world [--player-glb rig.glb]] [--verify-parity] [--frames N] [--scene world.gbew] [--look look.json] [--high] [--size WxH]\n\
                     Without a Look file or materials: Space or click pauses, arrows orbit, Esc closes.\n\
                     With --open-world: launches pure-Rust playable island (WASD move, Shift sprint, Space jump, B sculpt ridge, drag/arrows look).\n\
                     With --verify-parity: runs headless canonical 160 Hz open-world parity scenario (0 LOC TypeScript) and emits canonical JSON with 64-bit state_hash.\n{}",
                    stylized::HELP
                );
                return Ok(());
            }
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    if verify_parity {
        let summary = ganbate_runtime::parity::run_canonical_open_world_parity_scenario()
            .map_err(|e| format!("parity scenario failed: {e}"))?;
        let json = summary
            .to_json_compact()
            .map_err(|e| format!("parity JSON encode failed: {e}"))?;
        println!("{json}");
        return Ok(());
    }
    if open_world_mode {
        return open_world::run(
            look_path.as_deref(),
            player_glb.as_deref(),
            limit,
            high,
            size,
        );
    }
    if let Some(p) = &scene_path {
        let world = load_world(Path::new(p))?;
        if look_path.is_some() || !world.materials.is_empty() {
            return stylized::run(world, look_path.as_deref(), limit, high, size, p);
        }
    }
    observatory(scene_path, limit)
}

/// The built-in sculpture (or an unlit scene) through the Vulkan presenter.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn observatory(
    scene_path: Option<String>,
    limit: Option<u64>,
) -> Result<(), Box<dyn std::error::Error>> {
    use ganbate_engine::{
        Camera, Vec3,
        vulkan::present::{DesktopRenderer, PresentStatus},
        window::{Event, Key, Window},
    };
    use std::time::{Duration, Instant};
    let asset = scene_path
        .map(|p| -> Result<_, String> {
            let world = ganbate_engine::assets::cooked::decode(
                &ganbate_engine::assets::read_asset(std::path::Path::new(&p))?,
            )?;
            let scene = world.scene()?;
            let bounds = scene.bounds().ok_or("static scene has no finite bounds")?;
            Ok((scene, bounds))
        })
        .transpose()?;
    let window = Window::new("Ganbate Player", 800, 480)?;
    let mut gpu = DesktopRenderer::new(&window)?;
    println!(
        "Ganbate Player | {} | space/click: pause | arrows: orbit | Esc: close",
        gpu.device_name()
    );
    let mut presenter = gpu.presenter();
    let mut bounds = None;
    if let Some((scene, sphere)) = asset {
        presenter.set_static_scene(&scene)?;
        bounds = Some(sphere);
    }
    let mut last = Instant::now();
    let mut animation = 0.45f32;
    let mut angle = 0.4f32;
    let mut paused = false;
    'player: loop {
        while let Some(event) = window.poll() {
            match event {
                Event::Close | Event::Pressed(Key::Escape) => break 'player,
                Event::Pressed(Key::Space) | Event::Clicked(_, _) => paused = !paused,
                Event::Pressed(Key::Left) => angle -= 0.15,
                Event::Pressed(Key::Right) => angle += 0.15,
                _ => {}
            }
        }
        let now = Instant::now();
        if !paused && window.visible() {
            animation += (now - last).as_secs_f32().min(0.1) * 0.65;
        }
        last = now;
        let camera = Camera {
            eye: Vec3(angle.sin() * 5.7, 2.0, angle.cos() * 5.7),
            target: Vec3(0.0, 0.15, 0.0),
            vertical_fov_degrees: 43.0,
            near: 0.1,
            far: 60.0,
        };
        let clear = [0.03, 0.045, 0.07, 1.0];
        let status = if let Some(bounds) = bounds {
            presenter.draw_static(Camera::orbit(bounds, angle), clear)?
        } else {
            presenter.draw(&demo::gallery(animation), camera, clear)?
        };
        if limit.is_some_and(|n| presenter.stats().frames >= n) {
            break;
        }
        if status != PresentStatus::Presented {
            std::thread::sleep(Duration::from_millis(12));
        }
    }
    println!("Presentation {:?}", presenter.stats());
    Ok(())
}

#[cfg(target_os = "macos")]
fn observatory(_: Option<String>, _: Option<u64>) -> Result<(), Box<dyn std::error::Error>> {
    Err(
        "on macOS the player runs the stylized renderer on Metal: pass --scene world.gbew \
         (a scene with materials, or add --look look.json); the built-in observatory needs \
         the Vulkan presenter"
            .into(),
    )
}

/// The stylized renderer in a window: fly around, scrub the time of day, change the weather.
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
mod stylized {
    use ganbate_engine::cli::{FlyCamera, load_look_or_default, views_or_overview};
    use ganbate_engine::gpu::Device;
    use ganbate_engine::render::{
        Environment, Output, Quality, Renderer, TimeOfDay, Weather, math,
    };
    use ganbate_engine::window::{Event, Key, Window};
    use std::collections::HashSet;
    use std::path::Path;
    use std::time::{Duration, Instant};

    pub const HELP: &str = "With a Look file: W/A/S/D fly, Q/E down/up, arrows or left-drag look, \
Shift faster, 1-9 views, T/G time +/-, C day cycle, Y next weather, P pause motion, H help, Esc quit.";

    fn clock(hours: f32) -> String {
        let m = (hours.rem_euclid(24.0) * 60.0).round() as u32 % (24 * 60);
        format!("{:02}:{:02}", m / 60, m % 60)
    }

    pub fn run(
        world: ganbate_engine::world::World,
        look_path: Option<&str>,
        limit: Option<u64>,
        high: bool,
        size: (u32, u32),
        scene_name: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let file = load_look_or_default(look_path.map(Path::new))?;
        let window = Window::new("Ganbate Player", size.0, size.1)?;
        let mut device = Device::for_window(&window)?;
        let quality = if high {
            Quality::still()
        } else {
            Quality::realtime()
        };
        let (surface_size, surface_format) = (device.surface_size(), device.surface_format());
        let mut renderer = Renderer::new(
            &mut device,
            &world,
            file.look.clone(),
            quality,
            surface_size,
            Output::Surface(surface_format),
        )?;
        let views = views_or_overview(&file, renderer.bounds(), 50.0);
        let mut fly = FlyCamera::from_view(&views[0]);
        let mut fov = views[0].fov;
        let mut time: TimeOfDay = file.time;
        let presets = Weather::PRESETS;
        let mut weather_index = 0usize;
        let mut weather: Weather = file.weather;
        let mut held: HashSet<Key> = HashSet::new();
        let (mut dragging, mut last_pointer) = (false, None::<(i32, i32)>);
        let (mut cycle, mut paused) = (false, false);
        let mut seconds = 0.0f32;
        let mut frames = 0u64;
        let (mut fps_frames, mut fps_since, mut fps) = (0u32, Instant::now(), 0.0f32);
        let mut last = Instant::now();
        println!(
            "Ganbate Player | {} | {} | {} triangles, {} lamps\n{HELP}",
            device.name(),
            scene_name,
            renderer.triangles(),
            renderer.lights()
        );
        'frames: loop {
            while let Some(event) = window.poll() {
                match event {
                    Event::Close | Event::Pressed(Key::Escape) => break 'frames,
                    Event::Pressed(k) => {
                        if !held.insert(k) {
                            continue;
                        }
                        match k {
                            Key::Char(d @ b'1'..=b'9') => {
                                if let Some(v) = views.get((d - b'1') as usize) {
                                    fly = FlyCamera::from_view(v);
                                    fov = v.fov;
                                }
                            }
                            Key::Char(b'y') => {
                                weather_index = (weather_index + 1) % presets.len();
                                weather =
                                    Weather::preset(presets[weather_index]).unwrap_or(weather);
                            }
                            Key::Char(b'c') => cycle = !cycle,
                            Key::Char(b'p') | Key::Space => paused = !paused,
                            Key::Char(b'h') => println!("{HELP}"),
                            _ => {}
                        }
                    }
                    Event::Released(k) => {
                        held.remove(&k);
                    }
                    Event::Clicked(x, y) => {
                        dragging = true;
                        last_pointer = Some((x, y));
                    }
                    Event::Unclicked(..) => dragging = false,
                    Event::Focus(false) => {
                        // Releases that happen while unfocused never arrive.
                        held.clear();
                        dragging = false;
                    }
                    Event::Pointer(x, y) => {
                        if dragging {
                            if let Some((px, py)) = last_pointer {
                                fly.yaw += (x - px) as f32 * 0.004;
                                fly.pitch = (fly.pitch - (y - py) as f32 * 0.004).clamp(-1.5, 1.5);
                            }
                        }
                        last_pointer = Some((x, y));
                    }
                    _ => {}
                }
            }
            let now = Instant::now();
            let dt = (now - last).as_secs_f32().min(0.1);
            last = now;
            let down = |k: Key| held.contains(&k);
            let speed = if down(Key::Shift) { 16.0 } else { 4.0 } * dt;
            let f = fly.forward();
            let flat = math::normalize([f[0], 0.0, f[2]]);
            let right = math::normalize(math::cross(flat, [0.0, 1.0, 0.0]));
            let mut step = [0.0f32; 3];
            for (k, dir) in [
                (b'w', flat),
                (b's', math::scale(flat, -1.0)),
                (b'd', right),
                (b'a', math::scale(right, -1.0)),
                (b'e', [0.0, 1.0, 0.0]),
                (b'q', [0.0, -1.0, 0.0]),
            ] {
                if down(Key::Char(k)) {
                    step = math::add(step, dir);
                }
            }
            fly.pos = math::add(fly.pos, math::scale(step, speed));
            let turn = 1.3 * dt;
            if down(Key::Left) {
                fly.yaw -= turn;
            }
            if down(Key::Right) {
                fly.yaw += turn;
            }
            if down(Key::Up) {
                fly.pitch = (fly.pitch + turn).min(1.5);
            }
            if down(Key::Down) {
                fly.pitch = (fly.pitch - turn).max(-1.5);
            }
            if down(Key::Char(b't')) {
                time.hours = (time.hours + 1.5 * dt).rem_euclid(24.0);
            }
            if down(Key::Char(b'g')) {
                time.hours = (time.hours - 1.5 * dt).rem_euclid(24.0);
            }
            if cycle {
                time.hours = (time.hours + dt * 24.0 / 120.0).rem_euclid(24.0);
            }
            if !paused {
                seconds += dt;
            }
            if !window.visible() {
                std::thread::sleep(Duration::from_millis(30));
                continue;
            }
            let env = Environment::resolve(&time, &weather, &renderer.look().palette, seconds);
            let Some(frame) = device.acquire()? else {
                std::thread::sleep(Duration::from_millis(16));
                continue;
            };
            let surface = device.surface_size();
            if surface != renderer.size() {
                renderer.resize(&mut device, surface)?;
            }
            let mut enc = device.encoder();
            renderer.encode(
                &mut device,
                &mut enc,
                &fly.view(fov),
                &env,
                [0.0, 0.0],
                // A constant noise seed: without temporal filtering a per-frame seed flickers.
                0,
                Some(frame),
            )?;
            device.present(enc)?;
            frames += 1;
            fps_frames += 1;
            let since = fps_since.elapsed().as_secs_f32();
            if since >= 0.5 {
                fps = fps_frames as f32 / since;
                fps_frames = 0;
                fps_since = Instant::now();
                window.set_title(&format!(
                    "Ganbate Player | {} | {} | {:.0} fps | {}",
                    clock(time.hours),
                    presets
                        .iter()
                        .find(|p| Weather::preset(p) == Some(weather))
                        .unwrap_or(&"custom"),
                    fps,
                    device.name()
                ));
            }
            if limit.is_some_and(|n| frames >= n) {
                break;
            }
        }
        let errors = device.validation_errors();
        println!(
            "{frames} frames, last {fps:.1} fps, {} validation errors",
            errors.len()
        );
        if let Some(e) = errors.first() {
            return Err(e.clone().into());
        }
        Ok(())
    }
}

/// Interactive native open-world playable mode (`--open-world`, M7 zero-TS native parity).
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
mod open_world {
    use std::collections::HashSet;
    use std::path::Path;
    use std::time::{Duration, Instant};

    use ganbate_engine::cli::load_look_or_default;
    use ganbate_engine::gpu::Device;
    use ganbate_engine::render::{
        Environment, Output, Quality, Renderer, StageRendererBridge, TimeOfDay, UiOverlayRenderer,
        View, Weather,
    };
    use ganbate_engine::window::{Event, Key, Window};
    use ganbate_engine::world::World;
    use ganbate_physics::character::CharacterSettings;
    use ganbate_runtime::animgraph::SpringChain;
    use ganbate_runtime::character::LocomotionConfig;
    use ganbate_runtime::foliage::FoliageRule;
    use ganbate_runtime::input::Action;
    use ganbate_runtime::streaming::StreamingConfig;
    use ganbate_runtime::terrain::{SculptBrush, TerrainField};
    use ganbate_runtime::ui::{FlexAxis, UiKind, UiNode, UiStyle, layout_ui};
    use ganbate_runtime::world_props::DynamicPropShape;
    use ganbate_runtime::{DEFAULT_FIXED_DT, StageRuntime};

    pub fn run(
        look_path: Option<&str>,
        player_glb: Option<&str>,
        limit: Option<u64>,
        high: bool,
        size: (u32, u32),
    ) -> Result<(), Box<dyn std::error::Error>> {
        let file = load_look_or_default(look_path.map(Path::new))?;
        let window = Window::new("Ganbate Open-World (Pure Rust)", size.0, size.1)?;
        let mut device = Device::for_window(&window)?;
        let quality = if high {
            Quality::still()
        } else {
            Quality::realtime()
        };
        let (surface_size, surface_format) = (device.surface_size(), device.surface_format());
        let world = World::default();
        let mut renderer = Renderer::new(
            &mut device,
            &world,
            file.look.clone(),
            quality,
            surface_size,
            Output::Surface(surface_format),
        )?;

        let mut stage = StageRuntime::new(DEFAULT_FIXED_DT);
        let terrain = TerrainField::generate_coastal_island(65, 65, 4.0, 2026)?;
        let rules = vec![
            FoliageRule::coastal_cherry_tree(),
            FoliageRule::meadow_grass_tuft(),
            FoliageRule::coastal_boulder(),
            FoliageRule::highland_lantern_stone(),
        ];
        stage.attach_open_world_terrain(terrain, rules, StreamingConfig::default(), 2026)?;
        let _ = stage.populate_island_landmarks();
        stage.spawn_player(
            "player",
            [0.0, 2.35, 0.0],
            CharacterSettings::default(),
            LocomotionConfig::default(),
        );
        stage.anim_graph_mut().add_spring_chain(SpringChain::new(
            "traveler_scarf",
            [0.0, 3.8, 0.0],
            3,
            0.18,
            24.0,
            0.12,
        ));
        let _ = stage.step_fixed(16);

        let mut bridge = StageRendererBridge::new();
        if let Some(glb_path) = player_glb {
            let raw = std::fs::read(glb_path)?;
            let model = ganbate_engine::assets::model::load_glb(&raw)?;
            let empty_textures = vec![None; model.images.len()];
            let model_id = renderer.create_model(&mut device, model, &empty_textures)?;
            let _ = bridge.attach_player_model(&mut device, &mut renderer, model_id, 1.0, 0.0)?;
        } else {
            let _ = bridge.attach_builtin_explorer_avatar(&mut device, &mut renderer)?;
        }
        let mut hud = UiOverlayRenderer::default();
        let mut time = TimeOfDay {
            hours: 16.5,
            day_of_year: 112.0,
            latitude_deg: 35.0,
            ..TimeOfDay::default()
        };
        let presets = Weather::PRESETS;
        let mut weather_idx = 0usize;
        let mut weather = Weather {
            clouds: 0.25,
            rain: 0.0,
            mist: 0.06,
            wind: 1.4,
            petals: 0.35,
        };
        let mut held: HashSet<Key> = HashSet::new();
        let (mut dragging, mut last_ptr) = (false, None::<(i32, i32)>);
        let mut seconds = 0.0f32;
        let mut frames = 0u64;
        let mut prop_seq = 0u32;
        let mut last = Instant::now();

        println!(
            "Ganbate Open-World | {} | WASD move | Shift sprint | Space jump | B sculpt ridge | P drop physics boulder | Y weather | T/G time | Drag/Arrows look | Esc quit",
            device.name()
        );

        'frames: loop {
            while let Some(event) = window.poll() {
                match event {
                    Event::Close | Event::Pressed(Key::Escape) => break 'frames,
                    Event::Pressed(k) => {
                        if !held.insert(k) {
                            continue;
                        }
                        match k {
                            Key::Char(b'b') => {
                                if let Some(p) = stage.player() {
                                    let snap = p.snapshot();
                                    let fx =
                                        snap.feet_position[0] + snap.facing_yaw_rad.sin() * 8.0;
                                    let fz =
                                        snap.feet_position[2] - snap.facing_yaw_rad.cos() * 8.0;
                                    let _ =
                                        stage.sculpt_terrain(SculptBrush::Raise, fx, fz, 11.0, 3.5);
                                }
                            }
                            Key::Char(b'p') => {
                                if let Some(p) = stage.player() {
                                    let snap = p.snapshot();
                                    prop_seq += 1;
                                    let fx =
                                        snap.feet_position[0] + snap.facing_yaw_rad.sin() * 4.5;
                                    let fz =
                                        snap.feet_position[2] - snap.facing_yaw_rad.cos() * 4.5;
                                    let fy = snap.feet_position[1] + 5.5;
                                    let _ = stage.spawn_dynamic_prop(
                                        format!("boulder_{prop_seq}"),
                                        DynamicPropShape::Sphere { radius: 0.55 },
                                        [fx, fy, fz],
                                        [0.54, 0.52, 0.49, 1.0],
                                        "matte",
                                    );
                                }
                            }
                            Key::Char(b'y') => {
                                weather_idx = (weather_idx + 1) % presets.len();
                                weather = Weather::preset(presets[weather_idx]).unwrap_or(weather);
                            }
                            _ => {}
                        }
                    }
                    Event::Released(k) => {
                        held.remove(&k);
                    }
                    Event::Clicked(x, y) => {
                        dragging = true;
                        last_ptr = Some((x, y));
                    }
                    Event::Unclicked(..) => dragging = false,
                    Event::Focus(false) => {
                        held.clear();
                        dragging = false;
                    }
                    Event::Pointer(x, y) => {
                        if dragging && let Some((px, py)) = last_ptr {
                            stage.add_look_delta((x - px) as f32 * 0.005, (y - py) as f32 * 0.004);
                        }
                        last_ptr = Some((x, y));
                    }
                    _ => {}
                }
            }

            let now = Instant::now();
            let dt = (now - last).as_secs_f32().min(0.05);
            last = now;
            seconds += dt;

            let down = |k: Key| held.contains(&k);
            stage.set_action(Action::MoveForward, down(Key::Char(b'w')));
            stage.set_action(Action::MoveBackward, down(Key::Char(b's')));
            stage.set_action(Action::MoveLeft, down(Key::Char(b'a')));
            stage.set_action(Action::MoveRight, down(Key::Char(b'd')));
            stage.set_action(Action::Sprint, down(Key::Shift));
            stage.set_action(Action::Jump, down(Key::Space));
            if down(Key::Left) {
                stage.add_look_delta(-1.8 * dt, 0.0);
            }
            if down(Key::Right) {
                stage.add_look_delta(1.8 * dt, 0.0);
            }
            if down(Key::Up) {
                stage.add_look_delta(0.0, -1.2 * dt);
            }
            if down(Key::Down) {
                stage.add_look_delta(0.0, 1.2 * dt);
            }
            if down(Key::Char(b't')) {
                time.hours = (time.hours + 1.5 * dt).rem_euclid(24.0);
            }
            if down(Key::Char(b'g')) {
                time.hours = (time.hours - 1.5 * dt).rem_euclid(24.0);
            }

            let report = stage.advance(dt);
            if !window.visible() {
                std::thread::sleep(Duration::from_millis(24));
                continue;
            }
            let Some(frame) = device.acquire()? else {
                std::thread::sleep(Duration::from_millis(16));
                continue;
            };
            let surface = device.surface_size();
            if surface != renderer.size() {
                renderer.resize(&mut device, surface)?;
            }

            let stats = bridge.sync(&mut device, &mut renderer, &stage, &report)?;
            let view = View {
                name: "open_world".into(),
                eye: report.camera.eye,
                target: report.camera.target,
                up: report.camera.up,
                fov: report.camera.fov_y_deg,
                near: report.camera.near,
                ..View::default()
            };
            let speed = report.character.map_or(0.0, |c| c.horizontal_speed);
            let anim = report
                .anim_graph
                .as_ref()
                .map_or("idle", |a| a.state.as_str());
            let ui_tree = UiNode {
                id: "hud".into(),
                kind: UiKind::Panel,
                style: UiStyle {
                    axis: FlexAxis::Column,
                    width: Some(380.0),
                    ..UiStyle::default()
                },
                children: vec![
                    UiNode {
                        id: "title".into(),
                        kind: UiKind::Label {
                            text: format!(
                                "GANBATE OPEN-WORLD · {} ({:.1} M/S)",
                                anim.to_ascii_uppercase(),
                                speed
                            ),
                        },
                        style: UiStyle::default(),
                        children: Vec::new(),
                    },
                    UiNode {
                        id: "stream".into(),
                        kind: UiKind::Label {
                            text: format!(
                                "CELLS: {} GPU · FOLIAGE: {} · REV: {}",
                                stats.gpu_cells,
                                stats.gpu_foliage_instances,
                                stats.terrain_revision
                            ),
                        },
                        style: UiStyle::default(),
                        children: Vec::new(),
                    },
                ],
            };
            let layout = layout_ui(
                &ui_tree,
                surface.0 as f32,
                surface.1 as f32,
                &report.anchors,
            );
            hud.sync(
                &mut device,
                &mut renderer,
                &view,
                &layout,
                (surface.0 as f32, surface.1 as f32),
            )?;

            let env = Environment::resolve(&time, &weather, &renderer.look().palette, seconds);
            let mut enc = device.encoder();
            renderer.encode(
                &mut device,
                &mut enc,
                &view,
                &env,
                [0.0, 0.0],
                0,
                Some(frame),
            )?;
            device.present(enc)?;
            frames += 1;
            if limit.is_some_and(|n| frames >= n) {
                break;
            }
        }
        hud.destroy(&mut device, &mut renderer);
        bridge.destroy(&mut device, &mut renderer);
        Ok(())
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
fn main() {
    eprintln!("This version of the presented player requires Windows, Linux/X11 or macOS.");
    std::process::exit(1);
}
