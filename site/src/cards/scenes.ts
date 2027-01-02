// The six scenes, a fragment shader each. Where it can, a scene runs from left to
// right, so any one frame of it tells the whole story.

import { BEST, DIGEST, FRONTIER, HEADER, KEPT, KERNELS, PERIOD, PHYSICAL, PLOT, PROGRAMS, RANGES, REWRITES, ROUND, SHARDS, SLAB, SPREAD, TENSORS, TENSOR_EDGES, TILE, VIRTUAL, WAITS, settle } from './data';
import { onIce, table } from './look';

export interface Scene {
	fragment: string;
	/** What it reads from `uPoints`, three numbers to a point, at a moment in seconds. */
	points?: (seconds: number) => number[];
	/** The moment, in seconds, that stands for the scene when it cannot move. */
	still: number;
}

const float = (x: number) => x.toFixed(3);

/** A graph hashes into its digest from its leaves up. Between runs its nodes trade places, and the digest stays. */
const canon = onIce(`
${table('vec4', 'NODES', TENSORS)}${table('ivec2', 'EDGES', TENSOR_EDGES)}
vec2 node(int i, float turn) {
	return vec2(NODES[i].x, mix(NODES[i].y, NODES[i].z, turn));
}
void scene() {
	float run = uTime / 7.0;
	float beat = fract(run);
	float order = mod(floor(run), 2.0);
	float turn = mix(order, 1.0 - order, smoothstep(0.80, 0.97, beat));
	float front = beat * 11.5 - 0.7; // the layer the hash has reached
	vec2 root = node(${TENSORS.length - 1}, turn);
	for (int e = 0; e < ${TENSOR_EDGES.length}; e++) {
		int from = EDGES[e].x;
		vec2 w = wire(node(from, turn), node(EDGES[e].y, turn));
		shine(uLine, 0.55 * cover(w.y - 0.5));
		shine(uLive, cover(w.y - 0.9) * bump(w.x - front + NODES[from].w, 0.22));
	}
	vec2 w = wire(root, vec2(${float(DIGEST.first + DIGEST.pitch * (DIGEST.bytes - 1))}, 0.0));
	shine(uLine, 0.55 * cover(w.y - 0.5));
	for (int i = 0; i < ${TENSORS.length}; i++) {
		float since = front - NODES[i].w;
		float live = smoothstep(-0.1, 0.08, since) * exp(-max(since, 0.0) * 0.55);
		ice(hexagon(at - node(i, turn), 7.6), 3.0, NODES[i].w / 3.0, 0.9, 0.8 * live);
	}
	float k = clamp(round((at.x - ${float(DIGEST.first)}) / ${float(DIGEST.pitch)}), 0.0, ${float(DIGEST.bytes - 1)});
	float head = (front - 3.5) * 12.5;
	float live = smoothstep(k - 1.5, k + 0.6, head) * exp(-max(head - k, 0.0) * 0.09);
	float value = hash(ivec3(int(k), 7, 3));
	float reach = (15.0 + 46.0 * value) * sqrt(sin(3.1415927 * (k + 1.2) / ${float(DIGEST.bytes + 1.4)})) * (1.0 + 0.16 * live);
	ice(prism(vec2(at.x - ${float(DIGEST.first)} - k * ${float(DIGEST.pitch)}, at.y), 2.5, reach), 99.0, value, 1.0, 0.07 + 0.75 * live);
}`);

/** One column of a tile is read at a time. Unswizzled, its rows all queue on one group of banks; B128 sends each to its own. */
const swizzle = onIce(`
const float CELL = ${float(TILE.cell)};
const float LEFT = ${float(-4 * TILE.cell)};
const float TOP = ${float(TILE.top)};
float placed(float moment, int row) {
	return smoothstep(0.0, 1.0, (moment - 2.0 - 0.10 * float(row)) / 1.1) - smoothstep(0.0, 1.0, (moment - 14.6 - 0.05 * float(row)) / 0.9);
}
void scene() {
	float moment = mod(uTime, 16.0);
	float step_ = moment * 1.5;
	int column = int(mod(floor(step_), 8.0));
	float fresh = exp(-fract(step_) * 1.6);
	if (uPointer.z > 0.5) {
		column = int(clamp((uPointer.x - LEFT) / CELL, 0.0, 7.0));
		fresh = 0.6;
	}
	// The banks below take the reads of the column: one deep where no two rows share a bank.
	float group = floor((at.x - LEFT) / CELL);
	float base = TOP - ${float(TILE.rows * TILE.row)} - 30.0;
	float depth = 0.0;
	for (int row = 0; row < ${TILE.rows}; row++) {
		float cell = mix(float(column), float(column ^ row), placed(moment, row));
		depth += clamp(1.0 - abs(cell - group), 0.0, 1.0);
		// Each read falls from its cell to the bank that serves it.
		float y = TOP - (float(row) + 0.5) * ${float(TILE.row)};
		float beam = cover(abs(at.x - LEFT - (cell + 0.5) * CELL) - 1.1) * step(at.y, y) * step(base, at.y);
		shine(uLive, 0.32 * beam * (0.5 + 0.5 * fresh));
	}
	if (group >= 0.0 && group < 8.0) {
		vec2 q = vec2(at.x - LEFT - group * CELL, at.y - base);
		float lane = (fract(q.x / CELL * 4.0) - 0.5) * CELL / 4.0;
		ice(box(vec2(lane, q.y + 3.0), vec2(4.4, 2.2), 0.6), 1.0, 0.0, 0.6, 0.0);
		float layer = floor(q.y / 3.4);
		if (layer >= 0.0 && layer < 8.0) {
			float on = clamp(depth - layer, 0.0, 1.0);
			float tick = cover(box(vec2(lane, q.y - (layer + 0.5) * 3.4), vec2(4.2, 1.15), 0.4).x);
			shine(mix(uLive, uHeat, smoothstep(0.0, 1.0, layer)), tick * on * (0.55 + 0.45 * fresh));
		}
	}
	int row = int(floor((TOP - at.y) / ${float(TILE.row)}));
	if (row < 0 || row >= ${TILE.rows}) return;
	float y = at.y - TOP + (float(row) + 0.5) * ${float(TILE.row)};
	float away = placed(moment, row);
	for (int atom = 0; atom < 8; atom++) {
		vec2 q = vec2(at.x - LEFT - (mix(float(atom), float(atom ^ row), away) + 0.5) * CELL, y);
		float read = atom == column ? 1.0 : 0.0;
		vec3 shape = box(q, vec2(CELL * 0.5 - 1.6, 4.1), 1.2);
		ice(shape, 1.3, float(atom) / 7.0, mix(0.62, 1.0, read), read * (0.45 + 0.35 * fresh));
		// Sixteen bytes are four banks wide.
		float notch = abs(abs(abs(q.x) - CELL * 0.125) - CELL * 0.125);
		col = mix(col, uShade, 0.45 * cover(notch - 0.3) * cover(shape.x + 1.2));
	}
}`);

/** Equal programs drift in a cloud, then settle where their cost puts them, and the ones nothing beats light the frontier. */
const extract = onIce(`
${table('ivec2', 'REWRITES', REWRITES)}
uniform vec3 uPoints[${PROGRAMS.length}]; // where each program is, and how settled
const vec2 ORIGIN = vec2(${float(PLOT.left)}, ${float(PLOT.bottom)});
const vec2 SPAN = vec2(${float(PLOT.width)}, ${float(PLOT.height)});
// The frontier's height over ORIGIN at u, from 0 to 1 along it, and how steeply it falls there.
vec2 cheapest(float u) {
	float from = max(u, 0.0) + ${float(FRONTIER.start)};
	return vec2(SPAN.y * (${float(FRONTIER.floor)} + ${float(FRONTIER.bend)} / from), ${float(FRONTIER.bend)} * SPAN.y / SPAN.x / (from * from));
}
void scene() {
	float moment = mod(uTime, ${float(ROUND)});
	float here = smoothstep(3.0, 5.0, moment) * (1.0 - smoothstep(12.8, 14.0, moment));
	vec2 q = at - ORIGIN;
	shine(uLine, 0.75 * here * max(cover(abs(q.x + 6.0) - 0.5) * step(-6.0, q.y) * step(q.y, SPAN.y), cover(abs(q.y + 6.0) - 0.5) * step(-6.0, q.x) * step(q.x, SPAN.x + 6.0)));

	// A membrane of frost around programs that compute the same thing.
	float field = 0.0;
	for (int i = 0; i < ${PROGRAMS.length}; i++) {
		vec2 d = at - uPoints[i].xy;
		field += (1.0 - uPoints[i].z) * 130.0 / (dot(d, d) + 60.0);
	}
	float skin = 1.0 - smoothstep(0.5, 1.5, abs(field - 1.0) / max(fwidth(field), 1e-4));
	float inside = smoothstep(0.9, 1.5, field);
	col = mix(col, col * uFacet.y + uIce[1] * 0.10, inside * (1.0 - 0.6 * uOver));
	col = mix(col, uStain[1], 0.20 * uOver * inside);
	shine(uLine, 0.9 * skin);
	for (int e = 0; e < ${REWRITES.length}; e++) {
		vec3 a = uPoints[REWRITES[e].x], b = uPoints[REWRITES[e].y];
		vec2 p = at - a.xy, run = b.xy - a.xy;
		float s = clamp(dot(p, run) / dot(run, run), 0.0, 1.0);
		shine(uLine, 0.5 * (1.0 - a.z) * (1.0 - b.z) * cover(length(p - run * s) - 0.45));
	}

	// The frontier draws itself from cheap memory to cheap time, and everything above it costs more.
	float u = q.x / SPAN.x;
	vec2 lowest = cheapest(u);
	float off = (q.y - lowest.x) / sqrt(1.0 + lowest.y * lowest.y);
	float drawn = here * step(0.0, u) * step(u, 1.0) * smoothstep(u - 0.02, u + 0.02, (moment - 3.4) / 1.8);
	shine(uLive, drawn * (cover(abs(off) - 0.9) + 0.16 * exp(-max(off, 0.0) / 16.0) * step(0.0, off)));
	shine(uLive, 0.9 * drawn * cover(abs(off) - 1.6) * bump(u - fract((moment - 5.2) * 0.32) * 1.3, 0.05) * step(5.2, moment));

	// The objective slides up until it touches the best of them.
	const vec2 best = vec2(${PROGRAMS[BEST].slice(2).map(float).join(', ')});
	float lean = cheapest((best.x - ORIGIN.x) / SPAN.x).y;
	float met = smoothstep(5.4, 7.0, moment);
	vec2 d = at - best + vec2(0.0, 34.0 * (1.0 - met));
	float line = abs(d.y + lean * d.x) / sqrt(1.0 + lean * lean);
	float dash = smoothstep(0.42, 0.5, abs(fract(d.x / 7.0) - 0.5) + 0.2);
	shine(uLine, 1.1 * here * met * dash * cover(line - 0.5) * (1.0 - smoothstep(50.0, 92.0, abs(d.x))));

	for (int i = 0; i < ${PROGRAMS.length}; i++) {
		float there = uPoints[i].z;
		vec2 p = at - uPoints[i].xy;
		bool kept = i < ${KEPT};
		float beaten = kept ? 0.0 : there;
		ice(hexagon(p, kept ? 3.1 + 0.7 * there : 3.1 - 0.9 * there), 1.2, fract(float(i) * 0.2), 1.0 - 0.5 * beaten, kept ? 0.75 * there : 0.12 * (1.0 - there));
	}
	vec2 p = at - best;
	float chosen = here * smoothstep(6.6, 7.2, moment);
	float ring = abs(length(p) - mix(26.0, 12.0, smoothstep(6.6, 7.6, moment))) - 0.55;
	shine(uLive, chosen * cover(ring));
	if (chosen > 0.0) ice(prism(p, 5.0 * chosen, 9.5 * chosen), 99.0, 0.0, 1.0, 0.75);
}`);

/** Live ranges stream through the optimizer: a register each on the left, packed by a linear scan into a few on the right. */
const allocate = onIce(`
${table('vec4', 'RANGES', RANGES)}
void scene() {
	float packed_ = smoothstep(-52.0, 46.0, at.x);
	float bend = 6.0 * clamp((at.x + 52.0) / 98.0, 0.0, 1.0) * clamp((46.0 - at.x) / 98.0, 0.0, 1.0) / 98.0;
	// The registers themselves: many faint ones, then a few.
	float loose = (at.y / ${float(SPREAD.virtual)}) + ${float((VIRTUAL - 1) / 2)};
	shine(uLine, 0.16 * (1.0 - packed_) * cover(abs(loose - round(loose)) * ${float(SPREAD.virtual)} - 0.3) * step(-0.5, loose) * step(loose, ${float(VIRTUAL - 0.5)}));
	float tight = (at.y / ${float(SPREAD.physical)}) + ${float((PHYSICAL - 1) / 2)};
	shine(uLine, 0.30 * smoothstep(0.9, 1.0, packed_) * cover(abs(abs(fract(tight) - 0.5) - 0.5) * ${float(SPREAD.physical)} - 0.4) * step(-1.0, tight) * step(tight, ${float(PHYSICAL)}));
	// The pass they go through.
	shine(uLive, 0.10 * bump(at.x, 30.0));
	ice(box(at, vec2(1.5, 64.0), 1.0), 99.0, 0.5, 0.9, 0.25);
	for (int i = 0; i < ${RANGES.length}; i++) {
		vec4 range = RANGES[i];
		float from = (${float((VIRTUAL - 1) / 2)} - range.z) * ${float(SPREAD.virtual)};
		float to = (${float((PHYSICAL - 1) / 2)} - range.w) * ${float(SPREAD.physical)};
		float run = (to - from) * bend;
		float off = (at.y - mix(from, to, packed_)) / sqrt(1.0 + run * run);
		float thick = mix(1.05, ${float(SPREAD.physical * 0.39)}, packed_);
		float s = mod(at.x - uTime * 24.0 - range.x, ${float(PERIOD)});
		float end = max(-s, s - range.y);
		vec3 shape = abs(off) - thick > end ? vec3(abs(off) - thick, 0.0, sign(off)) : vec3(end, s > range.y * 0.5 ? 1.0 : -1.0, 0.0);
		ice(shape, mix(0.6, 1.5, packed_), mod(range.z * 0.37, 1.0), 1.0, 0.10 + 0.6 * bump(at.x, 22.0) + 0.14 * packed_);
	}
}`);

/** Loose operations ride in from the left, fit together, and leave as one kernel in the stream. */
const fuse = onIce(`
${table('vec4', 'SHARDS', SHARDS)}
const vec2 SLAB = vec2(${float(SLAB[0])}, ${float(SLAB[1])});
// The cell of the slab nearest to piece i, as half planes.
vec3 shard(vec2 p, int i) {
	vec3 shape = box(p, SLAB, 0.0);
	for (int j = 0; j < ${SHARDS.length}; j++) {
		if (j == i) continue;
		vec2 n = normalize(SHARDS[j].xy - SHARDS[i].xy);
		float d = dot(p - 0.5 * (SHARDS[i].xy + SHARDS[j].xy), n);
		if (d > shape.x) shape = vec3(d, n);
	}
	return shape;
}
void scene() {
	const float PITCH = 142.0;
	float flow = uTime * 17.0;
	float nearest = round((at.x - flow) / PITCH);
	float rail = smoothstep(0.0, 70.0, at.x);
	shine(uLine, 0.7 * rail * cover(abs(at.y) - 0.5));
	shine(uLive, 0.8 * rail * cover(abs(at.y) - 0.9) * bump(mod(at.x - uTime * 60.0, 71.0) - 35.0, 7.0));
	for (int k = -1; k <= 1; k++) {
		float id = nearest + float(k);
		float x = id * PITCH + flow;
		float whole = smoothstep(-150.0, 34.0, x);
		float apart = (1.0 - whole) * (1.0 - whole);
		float sealed = smoothstep(0.93, 1.0, whole);
		vec2 p = at - vec2(x, 0.0);
		float seam = smoothstep(0.55, 0.9, whole) * (1.0 - sealed);
		if (sealed < 1.0) for (int i = 0; i < ${SHARDS.length}; i++) {
			float turn = apart * (hash(ivec3(i, int(id) + 99, 4)) - 0.5) * 3.4;
			vec2 drift = 3.0 * (1.0 - whole) * vec2(sin(uTime * 0.9 + float(i) * 2.1), cos(uTime * 0.8 + float(i) * 1.3));
			vec2 q = p - SHARDS[i].xy - SHARDS[i].zw * 1.25 * apart - drift;
			mat2 spin = mat2(cos(turn), -sin(turn), sin(turn), cos(turn));
			vec3 shape = shard(spin * q + SHARDS[i].xy, i);
			shape.yz = shape.yz * spin;
			shape.x += 2.2 * (1.0 - whole);
			ice(shape, 2.6 * (1.0 - 0.7 * whole), fract(float(i) * 0.37), 0.95, 0.06 + 0.7 * seam * cover(-shape.x - 1.8));
		}
		if (sealed > 0.0) {
			vec3 before = col;
			ice(box(p, SLAB, 3.0 * sealed), 3.0, 0.15, 1.0, 0.20);
			// Inside, the fused kernel runs its loop as one.
			float lanes = cover(abs(fract(p.y / 8.0) - 0.5) * 8.0 - 2.1) * cover(box(p, SLAB - 6.0, 1.0).x);
			shine(uLive, lanes * (0.14 + 0.6 * bump(mod(p.x + 52.0 - uTime * 46.0 + 11.0 * floor(p.y / 8.0), 104.0) - 52.0, 20.0)));
			col = mix(before, col, sealed);
		}
	}
}`);

/** A step launches from one header at one address. New sizes go in the header, and the same graph runs them. */
const launch = onIce(`
${table('vec4', 'KERNELS', KERNELS.map((row) => [...row, 0]))}${table('vec4', 'WAITS', WAITS.map((row) => [...row, 0]))}
const vec2 HEADER = vec2(${float(HEADER.x)}, ${float(HEADER.y)});
const vec2 PAGE = vec2(${float(HEADER.width)}, ${float(HEADER.height)});
const float SPEED = 92.0;
const float EVERY = 5.6;
// Seconds since the step's front passed x, and which step that was.
vec2 since(float x) {
	float t = uTime - (x - HEADER.x) / SPEED;
	return vec2(mod(t, EVERY), floor(t / EVERY));
}
void scene() {
	vec2 here = since(at.x);
	float front = bump(here.x * SPEED, 15.0) + bump((EVERY - here.x) * SPEED, 5.0);
	vec2 w = wire(HEADER + vec2(PAGE.x, 0.0), KERNELS[0].xy);
	shine(uLine, 0.9 * cover(w.y - 0.5));
	shine(uLive, cover(w.y - 1.1) * front);
	for (int e = 0; e < ${WAITS.length}; e++) {
		w = wire(KERNELS[int(WAITS[e].x)].xy, KERNELS[int(WAITS[e].y)].xy);
		float early = WAITS[e].z; // a programmatic launch: dashed, and its pulse leaves ahead of the front
		float dash = mix(1.0, smoothstep(0.35, 0.5, abs(fract((at.x - uTime * 16.0) / 9.0) - 0.5) + 0.18), early);
		shine(mix(uLine, uLive, 0.55 * early), (0.75 + 0.1 * early) * dash * cover(w.y - 0.55));
		float ahead = since(at.x - 20.0 * early).x;
		shine(uLive, cover(w.y - 1.1) * (bump(ahead * SPEED, 15.0) + bump((EVERY - ahead) * SPEED, 5.0)));
	}
	for (int i = 0; i < ${KERNELS.length}; i++) {
		vec2 own = since(KERNELS[i].x - 14.0);
		int id = int(own.y) + 64;
		float size = mix(hash(ivec3(i, id - 1, 8)), hash(ivec3(i, id, 8)), smoothstep(0.0, 0.35, own.x));
		vec2 reach = vec2(KERNELS[i].z * (0.62 + 0.62 * size), 7.6);
		vec2 p = at - KERNELS[i].xy;
		float live = smoothstep(0.0, 0.1, own.x) * exp(-own.x * 1.25);
		ice(box(p, reach, 2.2), 2.0, fract(float(i) * 0.3), 1.0, 0.08 + 0.55 * live);
		// How far the kernel has run.
		float done = reach.x * (2.0 * smoothstep(0.0, 1.1, own.x) - 1.0);
		shine(uLive, 0.5 * live * cover(box(p, reach - 3.0, 0.5).x) * step(p.x, done));
	}
	vec2 own = since(HEADER.x);
	vec2 p = at - HEADER;
	float struck = exp(-own.x * 2.2);
	ice(box(p, PAGE, 3.0), 2.4, 0.6, 0.85, 0.05 + 0.10 * struck);
	// Its words: most keep their value, a few change with the step.
	vec2 q = (p + PAGE - 5.0) / vec2(6.17, 6.0);
	ivec2 word = ivec2(floor(q));
	if (word.x >= 0 && word.x < 6 && word.y >= 0 && word.y < 14) {
		float dot_ = cover(box((fract(q) - 0.5) * vec2(6.17, 6.0), vec2(2.1, 1.7), 0.5).x);
		float fixed_ = step(0.5, hash(ivec3(word, 2)));
		bool size = word.y > 9;
		float bit = size ? step(0.45, hash(ivec3(word, int(own.y) + 70))) : fixed_;
		shine(uLive, dot_ * (0.06 + bit * (size ? 0.55 + 0.45 * struck : 0.22)));
	}
}`);

/** Each card's scene, by the name its canvas carries. */
export const SCENES: Record<string, Scene> = {
	canon: { fragment: canon, still: 3.2 },
	swizzle: { fragment: swizzle, still: 8.1 },
	extract: { fragment: extract, still: 9.0, points: settle },
	allocate: { fragment: allocate, still: 6.0 },
	fuse: { fragment: fuse, still: 4.6 },
	launch: { fragment: launch, still: 7.4 },
};
