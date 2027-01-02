// How the cards draw: the hero's ice and aurora, cut into shapes that stand for
// tensors, registers and kernels, and lit from inside where something runs.

import { GLSL_AURORA, setAurora } from '../hero/aurora';
import { GLSL_HASH, type Program } from '../hero/gl';
import type { Theme } from '../hero/hero';
import { PALETTES, type Color, type Palette } from '../hero/palette';

/** The width, in CSS pixels, a scene is drawn for. */
export const WIDTH = 392;

export interface Look {
	palette: Palette;
	/** How strong the aurora is behind a card. */
	sky: number;
	/** The light of what runs and of what collides, and the lines between things. */
	live: Color;
	heat: Color;
	line: Color;
	/** The two colors ice takes where white ice would vanish on a pale sky. */
	stain: [Color, Color];
	/** 0 where light adds to what it falls on, 1 where it is painted over it. */
	over: 0 | 1;
}

export const LOOKS: Record<Theme, Look> = {
	dark: {
		palette: PALETTES.dark,
		sky: 0.42,
		live: [0.3, 0.9, 1.2],
		heat: [1.25, 0.42, 0.3],
		line: [0.2, 0.42, 0.58],
		stain: [[0, 0, 0], [0, 0, 0]],
		over: 0,
	},
	light: {
		palette: PALETTES.light,
		sky: 0.3,
		live: [0.0, 0.45, 0.74],
		heat: [0.88, 0.28, 0.18],
		line: [0.33, 0.54, 0.72],
		stain: [[0.4, 0.74, 0.94], [0.6, 0.6, 0.95]],
		over: 1,
	},
};

/** Set what a scene reads, on the program in use. */
export function setLook(gl: WebGL2RenderingContext, program: Program, { palette, ...look }: Look, seconds: number): void {
	setAurora(gl, program, palette.sky, seconds);
	gl.uniform1f(program.uniform('uSky'), look.sky);
	gl.uniform3fv(program.uniform('uIce'), palette.ice.flat());
	gl.uniform3fv(program.uniform('uShade'), palette.shade);
	gl.uniform3f(program.uniform('uFacet'), palette.rim, palette.lens, palette.glint);
	gl.uniform3fv(program.uniform('uLive'), look.live);
	gl.uniform3fv(program.uniform('uHeat'), look.heat);
	gl.uniform3fv(program.uniform('uLine'), look.line);
	gl.uniform3fv(program.uniform('uStain'), look.stain.flat());
	gl.uniform1f(program.uniform('uOver'), look.over);
}

/** A constant array in GLSL. */
export function table(type: 'vec4' | 'ivec2', name: string, rows: number[][]): string {
	const entries = rows.map((row) => `${type}(${row.map((x) => (type === 'vec4' ? x.toFixed(3) : x)).join(', ')})`);
	return `const ${type} ${name}[${rows.length}] = ${type}[${rows.length}](${entries.join(', ')});\n`;
}

/** The shader of a card: `body` defines `scene()`, which draws at `at`, from the card's middle with y up. */
export function onIce(body: string): string {
	return `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
uniform vec2 uHalf; // half the card's width and height, in the scene's units
uniform float uPixel; // the units a pixel covers
uniform vec3 uPointer; // where the pointer is, and how near
uniform float uSky;
uniform vec3 uIce[2];
uniform vec3 uShade;
uniform vec3 uFacet; // how dark a turned facet gets, how much ice brightens what is behind it, how hard it flashes
uniform vec3 uLive;
uniform vec3 uHeat;
uniform vec3 uLine;
uniform vec3 uStain[2];
uniform float uOver;
out vec4 outColor;
${GLSL_HASH}
${GLSL_AURORA}

vec2 at;
vec3 sky; // what is behind everything
vec3 col;

float cover(float sd) {
	return clamp(0.5 - sd / uPixel, 0.0, 1.0);
}

float bump(float x, float width) {
	return exp(-x * x / (width * width));
}

void shine(vec3 color, float amount) {
	col = mix(col + color * amount, mix(col, color, clamp(amount, 0.0, 1.0)), uOver);
}

// Shapes: the distance to the edge, then the way the nearest edge faces.
vec3 box(vec2 p, vec2 size, float corner) {
	vec2 d = abs(p) - size + corner;
	float sd = length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - corner;
	return vec3(sd, d.x > d.y ? vec2(sign(p.x), 0.0) : vec2(0.0, sign(p.y)));
}
vec3 hexagon(vec2 p, float size) {
	float side = round(atan(p.y, p.x) / 1.0471976) * 1.0471976;
	vec2 n = vec2(cos(side), sin(side));
	return vec3(dot(p, n) - size, n);
}
// A prism standing on end, pointed at both tips.
vec3 prism(vec2 p, float width, float reach) {
	vec2 a = abs(p);
	vec2 n = normalize(vec2(1.7, 1.0));
	float tip = dot(vec2(a.x, a.y - reach), n);
	float side = a.x - width;
	return tip > side ? vec3(tip, n * sign(p)) : vec3(side, sign(p.x), 0.0);
}

// A curve from a to b that leaves and arrives level: how far along it this point is, and how far from it.
vec2 wire(vec2 a, vec2 b) {
	float run = b.x - a.x;
	float s = clamp((at.x - a.x) / run, 0.0, 1.0);
	float off = at.y - mix(a.y, b.y, s * s * (3.0 - 2.0 * s));
	float slope = (b.y - a.y) * 6.0 * s * (1.0 - s) / run;
	return vec2(s, length(vec2(off / sqrt(1.0 + slope * slope), max(max(a.x - at.x, at.x - b.x), 0.0))));
}

// A piece of ice: how wide its slanted rim is, which of the two ices it is, how much of it there is, and the light inside it.
void ice(vec3 shape, float rim, float tint, float body, float live) {
	float shown = cover(shape.x);
	if (shown == 0.0) return;
	float slant = clamp((shape.x + rim) / uPixel + 0.5, 0.0, 1.0);
	vec3 n = normalize(vec3(shape.yz * slant * 0.85, 1.0));
	vec2 lamp = vec2(uHalf.x * (0.25 + 0.3 * sin(uTime * 0.23)), uHalf.y * 1.5);
	vec3 toLight = normalize(vec3(mix(lamp, uPointer.xy, 0.8 * uPointer.z) - at, 95.0));
	float lit = max(dot(n, toLight), 0.0);
	float flash = pow(max(dot(n, normalize(toLight + vec3(0.0, 0.0, 1.0))), 0.0), 70.0);
	vec3 hue = mix(uIce[0], uIce[1], tint);
	// Ice shows the sky behind it, and only a trace of the lines it lies on.
	vec3 face = mix(col, sky, 0.85) * uFacet.y + hue * body * (0.14 + 0.66 * lit * lit);
	face = mix(face, mix(uStain[0], uStain[1], tint), uOver * body * (0.85 - 0.35 * lit));
	face = mix(face, uShade, uFacet.x * slant * (1.0 - lit) * mix(1.0, 0.7, uOver));
	face += hue * uFacet.z * 0.16 * flash * body;
	col = mix(col, face, shown);
	shine(uLive, shown * live);
}

${body}
void main() {
	at = (vUv * 2.0 - 1.0) * uHalf;
	sky = aurora(vec2(at.x / 150.0 + 2.0, 0.5 + at.y / 160.0), uSky);
	sky = mix(sky, vec3(1.0), 0.5 * uOver);
	col = sky;
	// The pointer carries a little light over the pane.
	vec2 off = at - uPointer.xy;
	shine(uLive, 0.10 * uPointer.z * exp(-dot(off, off) / 3600.0));
	scene();
	outColor = vec4(col, 1.0);
}`;
}
