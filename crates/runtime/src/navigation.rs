//! Pure-Rust deterministic slope- and water-aware A* open-world terrain pathfinding (`navigation`).
//!
//! Operates directly over [`TerrainField`] height, normal, and biome splatmap samples using
//! deterministic cell-index tie-breaking so native x86_64/arm64 and WebAssembly produce identical
//! waypoint trails that dynamically route around sculpted cliffs and deep water.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::math::Vec3;
use crate::terrain::{SPLAT_SAND, SPLAT_STONE, TerrainField};

/// Tuning knobs for open-world A* pathfinding over [`TerrainField`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavConfig {
    /// Maximum traversable slope angle in degrees (steeper cliffs are blocked).
    pub max_slope_deg: f32,
    /// Minimum water depth margin below `terrain.sea_level_y` that remains wadeable.
    pub wade_depth_m: f32,
    /// Upper bound on A* node expansions to guarantee bounded frame cost.
    pub max_expansions: usize,
}

impl Default for NavConfig {
    fn default() -> Self {
        Self {
            max_slope_deg: 42.0,
            wade_depth_m: 0.25,
            max_expansions: 8_192,
        }
    }
}

/// Smoothed terrain-hugging 3D waypoint path returned by [`find_terrain_path`].
#[derive(Clone, Debug, PartialEq)]
pub struct NavPath {
    pub waypoints: Vec<Vec3>,
    pub total_length_m: f32,
    pub nodes_expanded: usize,
}

#[derive(Clone, Copy, Debug)]
struct OpenNode {
    f_bits: u32,
    idx: usize,
}

impl PartialEq for OpenNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_bits == other.f_bits && self.idx == other.idx
    }
}

impl Eq for OpenNode {}

impl Ord for OpenNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap order: smaller f-score first, deterministic tie-break on grid index.
        other
            .f_bits
            .cmp(&self.f_bits)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

impl PartialOrd for OpenNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn world_to_cell(terrain: &TerrainField, x: f32, z: f32) -> (u32, u32) {
    let i = (((x - terrain.origin_x) / terrain.cell_size_m).round() as i64)
        .clamp(0, (terrain.columns - 1) as i64) as u32;
    let j = (((z - terrain.origin_z) / terrain.cell_size_m).round() as i64)
        .clamp(0, (terrain.rows - 1) as i64) as u32;
    (i, j)
}

fn cell_to_world(terrain: &TerrainField, i: u32, j: u32) -> Vec3 {
    let wx = terrain.origin_x + i as f32 * terrain.cell_size_m;
    let wz = terrain.origin_z + j as f32 * terrain.cell_size_m;
    let wy = terrain.height_at(wx, wz);
    [wx, wy, wz]
}

fn nearest_walkable_cell(terrain: &TerrainField, ci: u32, cj: u32, min_y: f32) -> (u32, u32) {
    let cols = terrain.columns;
    let rows = terrain.rows;
    let is_dry = |i: u32, j: u32| terrain.heights[(j * cols + i) as usize] >= min_y;
    if is_dry(ci, cj) {
        return (ci, cj);
    }
    for radius in 1..=10i32 {
        let mut best: Option<(i32, u32, u32)> = None;
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                if dx.abs() != radius && dz.abs() != radius {
                    continue;
                }
                let ni = ci as i32 + dx;
                let nj = cj as i32 + dz;
                if ni < 0 || nj < 0 || ni >= cols as i32 || nj >= rows as i32 {
                    continue;
                }
                let (ui, uj) = (ni as u32, nj as u32);
                if is_dry(ui, uj) {
                    let d2 = dx * dx + dz * dz;
                    if best.is_none_or(|b| d2 < b.0) {
                        best = Some((d2, ui, uj));
                    }
                }
            }
        }
        if let Some((_, ui, uj)) = best {
            return (ui, uj);
        }
    }
    (ci, cj)
}

fn segment_walkable(terrain: &TerrainField, a: Vec3, b: Vec3, min_y: f32, max_tan: f32) -> bool {
    let dx = b[0] - a[0];
    let dz = b[2] - a[2];
    let dist = dx.hypot(dz);
    if dist < 1e-3 {
        return true;
    }
    let samples = ((dist / (terrain.cell_size_m * 0.5)).ceil() as usize).clamp(2, 64);
    let mut prev_h = terrain.height_at(a[0], a[2]);
    let step_len = dist / samples as f32;
    for s in 1..=samples {
        let t = s as f32 / samples as f32;
        let wx = a[0] + dx * t;
        let wz = a[2] + dz * t;
        let h = terrain.height_at(wx, wz);
        if h < min_y {
            return false;
        }
        if ((h - prev_h).abs() / step_len) > max_tan {
            return false;
        }
        prev_h = h;
    }
    true
}

/// Computes a deterministic slope- and water-aware A* path across `terrain` from `start` to `goal`.
pub fn find_terrain_path(
    terrain: &TerrainField,
    start: Vec3,
    goal: Vec3,
    config: NavConfig,
) -> Result<NavPath, String> {
    let cols = terrain.columns;
    let rows = terrain.rows;
    let total_cells = cols as usize * rows as usize;
    let min_y = terrain.sea_level_y - config.wade_depth_m;
    let max_tan = config.max_slope_deg.clamp(10.0, 80.0).to_radians().tan();

    let (raw_si, raw_sj) = world_to_cell(terrain, start[0], start[2]);
    let (raw_gi, raw_gj) = world_to_cell(terrain, goal[0], goal[2]);
    let (si, sj) = nearest_walkable_cell(terrain, raw_si, raw_sj, min_y);
    let (gi, gj) = nearest_walkable_cell(terrain, raw_gi, raw_gj, min_y);
    let start_idx = (sj * cols + si) as usize;
    let goal_idx = (gj * cols + gi) as usize;

    if start_idx == goal_idx {
        let p0 = [
            start[0],
            terrain.height_at(start[0], start[2]).max(start[1]),
            start[2],
        ];
        let p1 = [
            goal[0],
            terrain.height_at(goal[0], goal[2]).max(goal[1]),
            goal[2],
        ];
        let len = (p1[0] - p0[0]).hypot(p1[2] - p0[2]);
        return Ok(NavPath {
            waypoints: vec![p0, p1],
            total_length_m: len,
            nodes_expanded: 1,
        });
    }

    let mut g_score = vec![f32::INFINITY; total_cells];
    let mut came_from = vec![u32::MAX; total_cells];
    let mut closed = vec![false; total_cells];
    let mut open = BinaryHeap::new();

    let heuristic = |i: u32, j: u32| -> f32 {
        let dx = (gi as f32 - i as f32) * terrain.cell_size_m;
        let dz = (gj as f32 - j as f32) * terrain.cell_size_m;
        dx.hypot(dz) * 0.85
    };

    g_score[start_idx] = 0.0;
    open.push(OpenNode {
        f_bits: heuristic(si, sj).to_bits(),
        idx: start_idx,
    });

    const DIRS: [(i32, i32, f32); 8] = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, std::f32::consts::SQRT_2),
        (-1, 1, std::f32::consts::SQRT_2),
        (1, -1, std::f32::consts::SQRT_2),
        (-1, -1, std::f32::consts::SQRT_2),
    ];

    let mut expanded = 0usize;
    let mut reached = false;
    while let Some(cur) = open.pop() {
        if closed[cur.idx] {
            continue;
        }
        closed[cur.idx] = true;
        expanded += 1;
        if cur.idx == goal_idx {
            reached = true;
            break;
        }
        if expanded >= config.max_expansions {
            break;
        }

        let ci = (cur.idx as u32) % cols;
        let cj = (cur.idx as u32) / cols;
        let cur_h = terrain.heights[cur.idx];
        let cur_g = g_score[cur.idx];

        for &(dx, dz, step_scale) in &DIRS {
            let ni = ci as i32 + dx;
            let nj = cj as i32 + dz;
            if ni < 0 || nj < 0 || ni >= cols as i32 || nj >= rows as i32 {
                continue;
            }
            let n_idx = (nj as u32 * cols + ni as u32) as usize;
            if closed[n_idx] {
                continue;
            }
            let nh = terrain.heights[n_idx];
            if nh < min_y && n_idx != goal_idx {
                continue;
            }
            let horiz = step_scale * terrain.cell_size_m;
            let slope_tan = (nh - cur_h).abs() / horiz;
            if slope_tan > max_tan && n_idx != goal_idx {
                continue;
            }
            let splat = terrain.splats[n_idx];
            let biome_mult = 1.0 - splat[SPLAT_STONE] * 0.15 + splat[SPLAT_SAND] * 0.15;
            let step_cost = horiz * biome_mult * (1.0 + slope_tan * 2.2);
            let tent_g = cur_g + step_cost;
            if tent_g < g_score[n_idx] {
                g_score[n_idx] = tent_g;
                came_from[n_idx] = cur.idx as u32;
                let f = tent_g + heuristic(ni as u32, nj as u32);
                open.push(OpenNode {
                    f_bits: f.to_bits(),
                    idx: n_idx,
                });
            }
        }
    }

    if !reached {
        return Err("no walkable terrain path found between start and goal".into());
    }

    let mut raw_points: Vec<Vec3> = Vec::new();
    let mut trace = goal_idx;
    while trace != start_idx {
        let i = (trace as u32) % cols;
        let j = (trace as u32) / cols;
        raw_points.push(cell_to_world(terrain, i, j));
        let prev = came_from[trace];
        if prev == u32::MAX {
            break;
        }
        trace = prev as usize;
    }
    raw_points.push([
        start[0],
        terrain
            .height_at(start[0], start[2])
            .max(terrain.sea_level_y),
        start[2],
    ]);
    raw_points.reverse();
    if let Some(last) = raw_points.last_mut() {
        *last = [
            goal[0],
            terrain.height_at(goal[0], goal[2]).max(goal[1]),
            goal[2],
        ];
    }

    // String-pull smoothing: drop collinear / redundant grid corners when direct walk is safe.
    let mut smooth: Vec<Vec3> = Vec::with_capacity(raw_points.len());
    smooth.push(raw_points[0]);
    let mut anchor = 0usize;
    while anchor + 1 < raw_points.len() {
        let mut furthest = anchor + 1;
        for cand in (anchor + 2)..raw_points.len() {
            if segment_walkable(
                terrain,
                raw_points[anchor],
                raw_points[cand],
                min_y,
                max_tan,
            ) {
                furthest = cand;
            }
        }
        smooth.push(raw_points[furthest]);
        anchor = furthest;
    }

    let mut total_len = 0.0f32;
    for w in smooth.windows(2) {
        let dx = w[1][0] - w[0][0];
        let dy = w[1][1] - w[0][1];
        let dz = w[1][2] - w[0][2];
        total_len += (dx * dx + dy * dy + dz * dz).sqrt();
    }

    Ok(NavPath {
        waypoints: smooth,
        total_length_m: total_len,
        nodes_expanded: expanded,
    })
}

/// Samples up to `max_markers` evenly spaced terrain-following trail positions along `path`.
pub fn sample_trail_markers(
    terrain: &TerrainField,
    path: &NavPath,
    max_markers: usize,
) -> Vec<Vec3> {
    if path.waypoints.len() < 2 || max_markers == 0 || path.total_length_m < 0.5 {
        return Vec::new();
    }
    let count = ((path.total_length_m / 3.5).round() as usize).clamp(2, max_markers);
    let mut out = Vec::with_capacity(count);
    for k in 1..=count {
        let target_d = path.total_length_m * (k as f32 / (count + 1) as f32);
        let mut accum = 0.0f32;
        for w in path.waypoints.windows(2) {
            let dx = w[1][0] - w[0][0];
            let dy = w[1][1] - w[0][1];
            let dz = w[1][2] - w[0][2];
            let seg = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
            if accum + seg >= target_d {
                let t = ((target_d - accum) / seg).clamp(0.0, 1.0);
                let mx = w[0][0] + dx * t;
                let mz = w[0][2] + dz * t;
                let my = terrain.height_at(mx, mz).max(terrain.sea_level_y + 0.25) + 0.65;
                out.push([mx, my, mz]);
                break;
            }
            accum += seg;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::SculptBrush;

    #[test]
    fn astar_routes_around_sculpted_cliff_and_water_deterministically() {
        let mut terrain = TerrainField::generate_coastal_island(65, 65, 4.0, 2026).expect("island");
        let base = find_terrain_path(
            &terrain,
            [0.0, 2.0, 0.0],
            [0.0, 2.0, -28.0],
            NavConfig::default(),
        )
        .expect("base path");
        assert!(base.waypoints.len() >= 2);
        assert!(base.total_length_m >= 26.0 && base.total_length_m < 40.0);

        // Sculpt a steep impassable cliff directly across the straight route at (0, -14).
        terrain.sculpt_brush(SculptBrush::Raise, 0.0, -14.0, 10.0, 24.0);
        let detour = find_terrain_path(
            &terrain,
            [0.0, 2.0, 0.0],
            [0.0, 2.0, -28.0],
            NavConfig::default(),
        )
        .expect("detour path around sculpted cliff");
        assert!(
            detour.total_length_m > base.total_length_m + 1.5,
            "expected detour ({:.1}m) to route around cliff longer than base ({:.1}m)",
            detour.total_length_m,
            base.total_length_m
        );
        // Verify bit-exact repeatability.
        let detour2 = find_terrain_path(
            &terrain,
            [0.0, 2.0, 0.0],
            [0.0, 2.0, -28.0],
            NavConfig::default(),
        )
        .expect("detour 2");
        assert_eq!(detour, detour2);
    }
}
