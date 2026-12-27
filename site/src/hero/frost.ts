// The landing page's hero: rime on a window at night.
//
// Every point of ice carries the time at which it froze (crystals.ts), and every
// part of the pane keeps its own clock. Ice shows wherever the clock has passed
// the time its point froze, so running the clocks forward grows the crystals from
// their seeds to their tips and spells the word. The pointer warms the glass: it
// turns the clocks near it back, the tips melt first, and the same crystals grow
// again. Scrolling runs the clocks on until ice closes over the whole pane.

import {
	FULLSCREEN_VERTEX,
	GLSL_HASH,
	bindTarget,
	bindTexture,
	createContext,
	createFinish,
	createProgram,
	createTarget,
	destroyTarget,
	drawFullscreen,
	fitCanvas,
	prefersReducedMotion,
	runLoop,
	sampling,
	type Finish,
	type Target,
} from './gl';
import { NEEDLE_FLOATS, WIND, growFrost, type Word } from './crystals';
import { placementFor, quietFor } from './placement';
import type { Field, Theme } from './hero';

const DURATION = 3.6; // seconds for a clock to run from 0 to 1
const CLOCK_SCALE = 8; // CSS pixels per cell of the clocks
const SKY_SCALE = 6; // CSS pixels per pixel of the sky
const MAX_RATIO = 1.5;

// Draws one needle into the frost field: height of ice in CSS pixels, the time it
// froze, its facet, and whether it belongs to the word. Depth keeps the highest ice.
const NEEDLE_VERTEX = `#version 300 es
layout(location = 0) in vec4 aEnds;
layout(location = 1) in vec4 aShape; // half widths, then freezing times, at both ends
layout(location = 2) in vec2 aKind;
uniform vec2 uPane;
out float vAcross;
out float vHalf;
out float vTime;
flat out vec2 vKind;
void main() {
	float along = float(gl_VertexID & 1);
	float across = float(gl_VertexID >> 1) * 2.0 - 1.0;
	vec2 run = aEnds.zw - aEnds.xy;
	vec2 dir = run / max(length(run), 1e-3);
	vHalf = mix(aShape.x, aShape.y, along);
	vAcross = across;
	vTime = mix(aShape.z, aShape.w, along);
	vKind = aKind;
	vec2 p = mix(aEnds.xy, aEnds.zw, along) + dir * (along * 2.0 - 1.0) * vHalf * 0.6 + vec2(-dir.y, dir.x) * across * vHalf;
	gl_Position = vec4(p / uPane * 2.0 - 1.0, 0.0, 1.0);
}`;

const NEEDLE_FRAGMENT = `#version 300 es
precision highp float;
in float vAcross;
in float vHalf;
in float vTime;
flat in vec2 vKind;
out vec4 outColor;
void main() {
	// A roof of two flat facets.
	float height = vHalf * (1.0 - abs(vAcross));
	outColor = vec4(height, vTime, vKind);
	gl_FragDepth = 1.0 - clamp(height * 0.25, 0.0, 1.0);
}`;

// The film of ice under the word's crystals, so the glyphs read as one frozen stroke.
const FILM = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uWord;
uniform vec2 uSpan; // the word's left and right edges, as fractions of the pane
out vec4 outColor;
${GLSL_HASH}
void main() {
	float ink = texture(uWord, vec2(vUv.x, 1.0 - vUv.y)).a;
	float grain = hash(ivec3(ivec2(gl_FragCoord.xy) / 3, 5));
	float height = 0.34 * ink;
	float time = 0.1 + 0.3 * (vUv.x - uSpan.x) / (uSpan.y - uSpan.x) + 0.12 * grain;
	outColor = ink > 0.02 ? vec4(height, time, grain, 1.0) : vec4(0.0, 9.0, 0.0, 0.0);
	gl_FragDepth = 1.0 - height * 0.25;
}`;

const CLOCK = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uPrev;
uniform float uStep;
uniform float uEnd;
uniform vec4 uStroke;
uniform float uRadius;
uniform float uWarmth;
uniform float uAspect;
out vec4 outColor;
float segment(vec2 p, vec2 a, vec2 b) {
	vec2 pa = p - a, ba = b - a;
	return length(pa - ba * clamp(dot(pa, ba) / max(dot(ba, ba), 1e-9), 0.0, 1.0));
}
void main() {
	float clock = texture(uPrev, vUv).r;
	clock = clock > 0.999 ? uEnd : min(clock + uStep, 1.0);
	vec2 s = vec2(uAspect, 1.0);
	float d = segment(vUv * s, uStroke.xy * s, uStroke.zw * s) / uRadius;
	clock = min(clock, mix(uEnd, 1.0 - uWarmth, exp(-d * d)));
	outColor = vec4(clock, 0.0, 0.0, 1.0);
}`;

// What lies behind the glass, out of focus, so a small image of it is enough: the
// night, the aurora and its glow on the horizon, with drifting fog in the alpha.
const SKY = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
uniform float uAspect;
uniform float uTime;
uniform vec3 uBase;
uniform vec3 uRise;
uniform vec3 uCurtain[3];
uniform vec3 uGlow;
out vec4 outColor;
${GLSL_HASH}

float smoothNoise(vec2 q, int seed) {
	ivec2 i = ivec2(floor(q));
	vec2 f = fract(q);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(
		mix(hash(ivec3(i, seed)), hash(ivec3(i + ivec2(1, 0), seed)), u.x),
		mix(hash(ivec3(i + ivec2(0, 1), seed)), hash(ivec3(i + 1, seed)), u.x),
		u.y);
}

// One curtain of the aurora: a bright lower hem that fades upward in soft rays.
float curtain(vec2 q, float hem, float phase) {
	float x = q.x + 0.10 * sin(q.y * 3.1 + phase + uTime * 0.09);
	hem += 0.10 * sin(x * 2.3 + phase * 1.7 + uTime * 0.06) + 0.045 * sin(x * 5.7 - phase - uTime * 0.083);
	float up = q.y - hem;
	float rays = 0.45 + 0.55 * smoothNoise(vec2(x * 7.0 + up * 0.8, uTime * 0.11 + phase), 3);
	return smoothstep(-0.10, 0.07, up) * exp(-max(up, 0.0) * 3.4) * rays;
}

void main() {
	vec2 q = vUv * vec2(uAspect, 1.0);
	vec3 col = uBase + uRise * q.y;
	col += uCurtain[0] * curtain(q, 0.47, 0.0);
	col += uCurtain[1] * curtain(q * vec2(0.8, 1.0) + vec2(0.7, 0.0), 0.62, 2.4);
	col += uCurtain[2] * curtain(q * vec2(1.2, 1.0) + vec2(1.9, 0.0), 0.30, 4.6);
	vec2 d = q - vec2(uAspect * 0.9, 0.02);
	col += uGlow * exp(-dot(d, d) * 3.4);
	outColor = vec4(col, 0.6 + 0.4 * smoothNoise(q * 3.0 + uTime * 0.05, 9));
}`;

const RENDER = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
uniform sampler2D uFrost;
uniform sampler2D uClock;
uniform vec2 uPane; // CSS pixels
uniform vec2 uTexel;
uniform float uTime;
uniform vec2 uLight;
uniform sampler2D uSky;
uniform vec3 uIce[2];
uniform vec3 uShade;
uniform float uLens;
uniform float uRim;
uniform float uGlint;
uniform vec3 uFront;
uniform vec3 uFog;
out vec4 outColor;
${GLSL_HASH}

// The height of the ice that has frozen by now.
float frozen(vec4 frost, float clock) {
	return frost.r * smoothstep(0.0, 0.02, clock - frost.g);
}
float height(vec2 uv, float clock) {
	return frozen(texture(uFrost, uv), clock);
}

// Fog droplets on the wind, in three layers of depth.
float motes(vec2 p) {
	float sum = 0.0;
	for (int layer = 0; layer < 3; layer++) {
		float depth = float(layer);
		float size = 150.0 - 38.0 * depth;
		vec2 q = (p - vec2(${WIND[0].toFixed(2)}, ${WIND[1].toFixed(2)}) * uTime * (30.0 - 7.0 * depth) + vec2(0.0, 9.0 * sin(uTime * 0.4 + depth * 2.0))) / size;
		ivec2 cell = ivec2(floor(q));
		vec2 at = vec2(hash(ivec3(cell, 11 + layer)), hash(ivec3(cell, 21 + layer))) * 0.8 + 0.1;
		float r = (2.4 - 0.55 * depth) * (0.4 + 0.6 * hash(ivec3(cell, 31 + layer)));
		float d = length((fract(q) - at) * size) / r;
		sum += exp(-d * d) * (0.75 - 0.2 * depth);
	}
	return sum;
}

void main() {
	vec2 shape = vec2(uPane.x / uPane.y, 1.0);
	vec2 q = vUv * shape;
	float clock = texture(uClock, vUv).r;
	vec4 frost = texture(uFrost, vUv);
	float h = frozen(frost, clock);
	vec2 dx = vec2(uTexel.x, 0.0), dy = vec2(0.0, uTexel.y);
	vec2 slope = vec2(height(vUv + dx, clock) - height(vUv - dx, clock), height(vUv + dy, clock) - height(vUv - dy, clock))
		/ (2.0 * uTexel * uPane);
	vec3 n = normalize(vec3(-slope, 1.0));
	float facet = frost.b * 6.2831853;
	float cover = smoothstep(0.04, 0.42, h);

	vec4 behind = texture(uSky, vUv);
	vec3 col = behind.rgb;

	// Ice bends what is behind it and scatters the light that falls on it.
	vec3 toLight = normalize(vec3(uLight - q, 0.55));
	float lit = max(dot(n, toLight), 0.0);
	vec3 bent = texture(uSky, vUv - n.xy * 0.16 / shape).rgb;
	vec3 tint = mix(uIce[0], uIce[1], 0.5 + 0.5 * sin(facet));
	vec3 crystal = bent * uLens + tint * (0.16 + 0.84 * lit * lit) * (0.55 + 0.45 * smoothstep(0.2, 1.5, h) + 0.5 * frost.a);
	crystal = mix(crystal, uShade, uRim * smoothstep(0.25, 0.75, 1.0 - n.z) * (1.0 - lit));
	col = mix(col, crystal, cover * (0.72 + 0.28 * frost.a));

	// Each needle's facets lean their own way, so they catch the light one after another.
	vec3 halfway = normalize(toLight + vec3(0.0, 0.0, 1.0));
	vec3 lean = normalize(n + 0.30 * vec3(cos(facet * 3.0 + uTime * 0.22), sin(facet * 5.0 + uTime * 0.17), 0.0));
	float glint = pow(max(dot(lean, halfway), 0.0), 160.0);
	col += tint * uGlint * glint * cover;

	// Water gives off heat as it freezes: the growing front glows while the clock runs.
	float since = clock - frost.g;
	float running = clock < 1.0 ? 1.0 - smoothstep(0.94, 1.0, clock) : smoothstep(1.0, 1.05, clock) * (1.0 - smoothstep(1.7, 2.0, clock));
	col += uFront * running * cover * exp(-max(since, 0.0) * 22.0);

	// Before it freezes the glass is fogged, and the wind carries more fog past it.
	float fog = 0.55 * (1.0 - smoothstep(0.0, 0.75, clock)) * behind.a;
	col = mix(col, uFog, fog * (1.0 - cover));
	col += uIce[0] * motes(vUv * uPane) * 0.30 * (1.0 - 0.8 * cover);
	outColor = vec4(col, 1.0);
}`;

type Color = [number, number, number];

interface Palette {
	/** The sky: a base color, what it gains toward the top, three curtains of aurora and a glow low on the right. */
	base: Color;
	rise: Color;
	curtains: [Color, Color, Color];
	glow: Color;
	/** Ice: the two tints its facets take, the color of a facet turned from the light, and how strongly it takes it. */
	ice: [Color, Color];
	shade: Color;
	rim: number;
	/** How much ice brightens what it shows, and how hard its facets flash. */
	lens: number;
	glint: number;
	/** The light of water freezing, and the fog before it does. */
	front: Color;
	fog: Color;
	finish: Finish;
}

const PALETTES: Record<Theme, Palette> = {
	dark: {
		base: [0.008, 0.02, 0.042],
		rise: [0.008, 0.02, 0.05],
		curtains: [
			[0.03, 0.42, 0.46],
			[0.16, 0.13, 0.5],
			[0.02, 0.2, 0.34],
		],
		glow: [0.1, 0.06, 0.13],
		ice: [
			[0.42, 0.68, 0.86],
			[0.52, 0.56, 0.92],
		],
		shade: [0.01, 0.05, 0.12],
		rim: 0.55,
		lens: 1.15,
		glint: 2.6,
		front: [0.35, 0.95, 1.25],
		fog: [0.07, 0.115, 0.165],
		finish: { threshold: 0.62, glow: [0.5, 0.55], vignette: 0.55, knee: 0.8 },
	},
	light: {
		base: [0.88, 0.945, 0.985],
		rise: [-0.12, -0.07, -0.01],
		curtains: [
			[-0.34, -0.08, -0.01],
			[-0.16, -0.17, 0],
			[-0.16, -0.05, 0],
		],
		glow: [0.1, 0.03, -0.02],
		ice: [
			[0.46, 0.44, 0.4],
			[0.42, 0.4, 0.42],
		],
		shade: [0.1, 0.35, 0.6],
		rim: 0.85,
		lens: 0.82,
		glint: 0.7,
		front: [0.3, 0.3, 0.25],
		fog: [0.93, 0.96, 0.985],
		finish: { threshold: 1, glow: [0.1, 0.08], vignette: 0.1, knee: 1 },
	},
};

/** The word in the CSS font `family`, drawn where the layout leaves room for it. */
function drawWord(hero: HTMLElement, w: number, h: number, text: string, family: string): { canvas: HTMLCanvasElement; word: Word } {
	const canvas = document.createElement('canvas');
	canvas.width = w;
	canvas.height = h;
	const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
	ctx.font = `650 100px ${family}`;
	const probe = ctx.measureText(text);
	const ink = probe.actualBoundingBoxLeft + probe.actualBoundingBoxRight;
	const place = placementFor(hero, (probe.actualBoundingBoxAscent + probe.actualBoundingBoxDescent) / ink);
	const scale = place.width / ink;
	ctx.font = `650 ${100 * scale}px ${family}`;
	const ascent = probe.actualBoundingBoxAscent * scale;
	const descent = probe.actualBoundingBoxDescent * scale;
	ctx.fillText(text, place.cx - place.width / 2 + probe.actualBoundingBoxLeft * scale, place.cy + (ascent - descent) / 2);
	const pixels = ctx.getImageData(0, 0, w, h).data;
	const mask = new Uint8Array(w * h);
	for (let y = 0; y < h; y++) {
		for (let x = 0; x < w; x++) mask[(h - 1 - y) * w + x] = pixels[(y * w + x) * 4 + 3] > 127 ? 1 : 0;
	}
	const middle = h - place.cy;
	const half = (ascent + descent) / 2;
	return { canvas, word: { mask, box: [place.cx - place.width / 2, middle - half, place.cx + place.width / 2, middle + half] } };
}

/**
 * Run the frost on `canvas`, filling `hero`, with the ice spelling `text` in the
 * CSS font `family`, which must have loaded. Returns null when the browser has no
 * GPU to run it.
 */
export function startFrost(hero: HTMLElement, canvas: HTMLCanvasElement, text: string, family: string, theme: Theme): Field | null {
	const gl = createContext(canvas);
	if (!gl) return null;
	const reduced = prefersReducedMotion();
	let palette = PALETTES[theme];

	const vao = gl.createVertexArray()!;
	const needle = createProgram(gl, NEEDLE_VERTEX, NEEDLE_FRAGMENT);
	const film = createProgram(gl, FULLSCREEN_VERTEX, FILM);
	const clock = createProgram(gl, FULLSCREEN_VERTEX, CLOCK);
	const sky = createProgram(gl, FULLSCREEN_VERTEX, SKY);
	const render = createProgram(gl, FULLSCREEN_VERTEX, RENDER);
	const finish = createFinish(gl, vao);
	const seed = (Math.random() * 2 ** 31) >>> 0;

	let pane: [number, number] = [0, 0];
	let frost: Target | null = null;
	let backdrop: Target | null = null;
	let image: Target | null = null;
	let clocks: [Target, Target] | null = null;
	let elapsed = reduced ? DURATION : 0;

	/** Draw the grown needles, and the film under the word, into the frost field. */
	const freeze = (target: Target, w: number, h: number) => {
		const drawn = drawWord(hero, w, h, text, family);
		const needles = growFrost(w, h, drawn.word, quietFor(hero), seed);
		const texture = gl.createTexture()!;
		gl.bindTexture(gl.TEXTURE_2D, texture);
		gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, drawn.canvas);
		sampling(gl, gl.LINEAR);

		gl.enable(gl.DEPTH_TEST);
		gl.depthFunc(gl.LESS);
		bindTarget(gl, target);
		gl.clearBufferfv(gl.COLOR, 0, [0, 9, 0, 0]);
		gl.clearBufferfv(gl.DEPTH, 0, [1]);
		gl.useProgram(film.program);
		bindTexture(gl, 0, texture, film.uniform('uWord'));
		gl.uniform2f(film.uniform('uSpan'), drawn.word.box[0] / w, drawn.word.box[2] / w);
		drawFullscreen(gl, vao, target);

		const quads = gl.createVertexArray()!;
		const buffer = gl.createBuffer()!;
		gl.bindVertexArray(quads);
		gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
		gl.bufferData(gl.ARRAY_BUFFER, needles, gl.STATIC_DRAW);
		for (const [location, size, offset] of [[0, 4, 0], [1, 4, 16], [2, 2, 32]] as const) {
			gl.enableVertexAttribArray(location);
			gl.vertexAttribPointer(location, size, gl.FLOAT, false, NEEDLE_FLOATS * 4, offset);
			gl.vertexAttribDivisor(location, 1);
		}
		gl.useProgram(needle.program);
		gl.uniform2f(needle.uniform('uPane'), w, h);
		gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, needles.length / NEEDLE_FLOATS);
		gl.disable(gl.DEPTH_TEST);
		gl.deleteVertexArray(quads);
		gl.deleteBuffer(buffer);
		gl.deleteTexture(texture);
	};

	const build = () => {
		const w = Math.max(1, canvas.clientWidth);
		const h = Math.max(1, canvas.clientHeight);
		if (w === pane[0] && h === pane[1]) return;
		pane = [w, h];
		fitCanvas(canvas, MAX_RATIO);
		for (const target of [frost, backdrop, image, ...(clocks ?? [])]) if (target) destroyTarget(gl, target);
		frost = createTarget(gl, canvas.width, canvas.height, true);
		backdrop = createTarget(gl, Math.ceil(w / SKY_SCALE), Math.ceil(h / SKY_SCALE));
		image = createTarget(gl, canvas.width, canvas.height);
		freeze(frost, w, h);
		const cw = Math.ceil(w / CLOCK_SCALE);
		const ch = Math.ceil(h / CLOCK_SCALE);
		clocks = [createTarget(gl, cw, ch), createTarget(gl, cw, ch)];
		// After a resize the pane resumes where its clocks were.
		bindTarget(gl, clocks[0]);
		gl.clearBufferfv(gl.COLOR, 0, [Math.min(1, elapsed / DURATION), 0, 0, 1]);
	};

	// The pointer's path since the last frame, as fractions of the pane with y up, and where it draws the light.
	let stroke: [number, number, number, number] | null = null;
	let pointer: [number, number] | null = null;
	const light: [number, number] = [0.6, 1.0];
	if (!reduced) {
		hero.addEventListener('pointermove', (event) => {
			const rect = canvas.getBoundingClientRect();
			const at: [number, number] = [(event.clientX - rect.left) / rect.width, 1 - (event.clientY - rect.top) / rect.height];
			const from = pointer ?? at;
			stroke = [stroke?.[0] ?? from[0], stroke?.[1] ?? from[1], at[0], at[1]];
			pointer = at;
		}, { passive: true });
		hero.addEventListener('pointerleave', () => (pointer = null));
	}

	const frame = (seconds: number, dt: number) => {
		if (!frost || !backdrop || !image || !clocks) return;
		elapsed += dt;
		const aspect = pane[0] / pane[1];
		const box = hero.getBoundingClientRect();
		const scrolled = Math.min(1, Math.max(0, -box.top / (0.8 * box.height)));

		// 1. Every clock runs forward; the pointer turns the ones near it back.
		const [prev, next] = clocks;
		gl.useProgram(clock.program);
		bindTexture(gl, 0, prev.texture, clock.uniform('uPrev'));
		gl.uniform1f(clock.uniform('uStep'), reduced ? 1 : dt / DURATION);
		gl.uniform1f(clock.uniform('uEnd'), 1 + scrolled);
		const [ax, ay, bx, by] = stroke ?? [-9, -9, -9, -9];
		gl.uniform4f(clock.uniform('uStroke'), ax, ay, bx, by);
		gl.uniform1f(clock.uniform('uRadius'), Math.min(0.085, 95 / pane[1]));
		gl.uniform1f(clock.uniform('uWarmth'), stroke ? 0.9 : 0);
		gl.uniform1f(clock.uniform('uAspect'), aspect);
		drawFullscreen(gl, vao, next);
		clocks = [next, prev];
		stroke = null;

		// 2. Draw the sky.
		gl.useProgram(sky.program);
		gl.uniform1f(sky.uniform('uAspect'), aspect);
		gl.uniform1f(sky.uniform('uTime'), seconds % 3600);
		gl.uniform3fv(sky.uniform('uBase'), palette.base);
		gl.uniform3fv(sky.uniform('uRise'), palette.rise);
		gl.uniform3fv(sky.uniform('uCurtain'), palette.curtains.flat());
		gl.uniform3fv(sky.uniform('uGlow'), palette.glow);
		drawFullscreen(gl, vao, backdrop);

		// 3. Draw the pane before it. The light drifts, and leans toward the pointer.
		const rest = [0.62 + 0.16 * Math.sin(seconds * 0.13), 0.98 + 0.06 * Math.cos(seconds * 0.11)];
		const goal = pointer ? [0.35 * rest[0] + 0.65 * pointer[0], 0.35 * rest[1] + 0.65 * (pointer[1] + 0.12)] : rest;
		const ease = reduced ? 1 : 1 - Math.exp(-dt * 2.6);
		light[0] += (goal[0] - light[0]) * ease;
		light[1] += (goal[1] - light[1]) * ease;
		gl.useProgram(render.program);
		bindTexture(gl, 0, frost.texture, render.uniform('uFrost'));
		bindTexture(gl, 1, next.texture, render.uniform('uClock'));
		bindTexture(gl, 2, backdrop.texture, render.uniform('uSky'));
		gl.uniform2f(render.uniform('uPane'), pane[0], pane[1]);
		gl.uniform2f(render.uniform('uTexel'), 1 / frost.width, 1 / frost.height);
		gl.uniform1f(render.uniform('uTime'), seconds % 3600);
		gl.uniform2f(render.uniform('uLight'), light[0] * aspect, light[1]);
		gl.uniform3fv(render.uniform('uIce'), palette.ice.flat());
		gl.uniform3fv(render.uniform('uShade'), palette.shade);
		gl.uniform1f(render.uniform('uRim'), palette.rim);
		gl.uniform1f(render.uniform('uLens'), palette.lens);
		gl.uniform1f(render.uniform('uGlint'), palette.glint);
		gl.uniform3fv(render.uniform('uFront'), palette.front);
		gl.uniform3fv(render.uniform('uFog'), palette.fog);
		drawFullscreen(gl, vao, image);

		// 4. Let the brightest ice glow.
		finish(image, palette.finish);
	};

	const settle = () => {
		build();
		if (reduced) frame(0, 0);
	};
	let resizing = 0;
	addEventListener('resize', () => {
		clearTimeout(resizing);
		resizing = window.setTimeout(settle, 150);
	});
	settle();
	if (!reduced) runLoop(canvas, frame);
	return {
		setTheme(next) {
			palette = PALETTES[next];
			if (reduced) frame(0, 0);
		},
	};
}
