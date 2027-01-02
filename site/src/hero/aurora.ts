// The night sky behind the ice: a dark that lifts toward the top, and three curtains
// of aurora drifting across it.

import type { Program } from './gl';
import type { Sky } from './palette';

/** `aurora(q, gain)`, the sky at a point where the pane is one unit high, its curtains as strong as `gain`. Needs GLSL_HASH. */
export const GLSL_AURORA = `
uniform float uTime;
uniform vec3 uBase;
uniform vec3 uRise;
uniform vec3 uCurtain[3];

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

vec3 aurora(vec2 q, float gain) {
	vec3 col = uBase + uRise * q.y;
	col += gain * uCurtain[0] * curtain(q, 0.47, 0.0);
	col += gain * uCurtain[1] * curtain(q * vec2(0.8, 1.0) + vec2(0.7, 0.0), 0.62, 2.4);
	col += gain * uCurtain[2] * curtain(q * vec2(1.2, 1.0) + vec2(1.9, 0.0), 0.30, 4.6);
	return col;
}`;

/** Set what `aurora` reads, on the program in use. */
export function setAurora(gl: WebGL2RenderingContext, { uniform }: Program, sky: Sky, seconds: number): void {
	gl.uniform1f(uniform('uTime'), seconds);
	gl.uniform3fv(uniform('uBase'), sky.base);
	gl.uniform3fv(uniform('uRise'), sky.rise);
	gl.uniform3fv(uniform('uCurtain'), sky.curtains.flat());
}
