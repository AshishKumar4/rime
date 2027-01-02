// A small WebGL2 toolkit for the landing page's hero and cards: programs, float render
// targets, a fullscreen triangle, a finishing pass that glows, and a frame loop that sleeps when
// the canvas is off screen or the tab is hidden.

export function prefersReducedMotion(): boolean {
	return matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/** Whether the CPU draws for `gl`: headless Chrome's SwiftShader and Mesa's llvmpipe flag no performance caveat but name themselves. */
export function isSoftware(gl: WebGL2RenderingContext): boolean {
	const debug = gl.getExtension('WEBGL_debug_renderer_info');
	return /swiftshader|llvmpipe|softpipe|software|basic render/i.test(String(gl.getParameter(debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER)));
}

/**
 * A WebGL2 context that can render to float textures, or null. A browser that
 * emulates the GPU on the CPU also gets null: it would run these shaders at a few
 * frames a second and block the page, so the caller shows a still frame instead.
 */
export function createContext(canvas: HTMLCanvasElement): WebGL2RenderingContext | null {
	const gl = canvas.getContext('webgl2', {
		alpha: false,
		antialias: false,
		depth: false,
		stencil: false,
		powerPreference: 'high-performance',
		failIfMajorPerformanceCaveat: true,
	});
	if (!gl) return null;
	if (isSoftware(gl) || !gl.getExtension('EXT_color_buffer_float')) {
		gl.getExtension('WEBGL_lose_context')?.loseContext();
		return null;
	}
	return gl;
}

export const FULLSCREEN_VERTEX = `#version 300 es
out vec2 vUv;
void main() {
	vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
	vUv = p;
	gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

export interface Program {
	program: WebGLProgram;
	uniform(name: string): WebGLUniformLocation | null;
}

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
	const shader = gl.createShader(type)!;
	gl.shaderSource(shader, source);
	gl.compileShader(shader);
	if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
		const numbered = source
			.split('\n')
			.map((line, i) => `${String(i + 1).padStart(3)} ${line}`)
			.join('\n');
		throw new Error(`shader compile failed: ${gl.getShaderInfoLog(shader)}\n${numbered}`);
	}
	return shader;
}

export function createProgram(gl: WebGL2RenderingContext, vertex: string, fragment: string): Program {
	const program = gl.createProgram()!;
	gl.attachShader(program, compileShader(gl, gl.VERTEX_SHADER, vertex));
	gl.attachShader(program, compileShader(gl, gl.FRAGMENT_SHADER, fragment));
	gl.linkProgram(program);
	if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
		throw new Error(`program link failed: ${gl.getProgramInfoLog(program)}`);
	}
	const cache = new Map<string, WebGLUniformLocation | null>();
	return {
		program,
		uniform(name) {
			if (!cache.has(name)) cache.set(name, gl.getUniformLocation(program, name));
			return cache.get(name)!;
		},
	};
}

/** Clamp a bound 2D texture to its edges, with one filter for both directions. */
export function sampling(gl: WebGL2RenderingContext, filter: number): void {
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
	gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
}

export interface Target {
	texture: WebGLTexture;
	framebuffer: WebGLFramebuffer;
	depth: WebGLRenderbuffer | null;
	width: number;
	height: number;
}

/** A half-float RGBA texture with a framebuffer, and a depth buffer where `depth` asks for one. */
export function createTarget(gl: WebGL2RenderingContext, width: number, height: number, depth = false): Target {
	const texture = gl.createTexture()!;
	gl.bindTexture(gl.TEXTURE_2D, texture);
	gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, width, height);
	sampling(gl, gl.LINEAR);
	const framebuffer = gl.createFramebuffer()!;
	gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
	gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
	let renderbuffer: WebGLRenderbuffer | null = null;
	if (depth) {
		renderbuffer = gl.createRenderbuffer()!;
		gl.bindRenderbuffer(gl.RENDERBUFFER, renderbuffer);
		gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);
		gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, renderbuffer);
	}
	const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
	gl.bindFramebuffer(gl.FRAMEBUFFER, null);
	if (status !== gl.FRAMEBUFFER_COMPLETE) throw new Error(`framebuffer incomplete: 0x${status.toString(16)}`);
	return { texture, framebuffer, depth: renderbuffer, width, height };
}

export function destroyTarget(gl: WebGL2RenderingContext, target: Target): void {
	gl.deleteTexture(target.texture);
	gl.deleteFramebuffer(target.framebuffer);
	gl.deleteRenderbuffer(target.depth);
}

/** Bind `target`, or the canvas when it is null, and cover it with the viewport. */
export function bindTarget(gl: WebGL2RenderingContext, target: Target | null): void {
	gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.framebuffer : null);
	gl.viewport(0, 0, target ? target.width : gl.drawingBufferWidth, target ? target.height : gl.drawingBufferHeight);
}

/** Draw the fullscreen triangle into `target`, or the canvas when it is null. */
export function drawFullscreen(gl: WebGL2RenderingContext, vao: WebGLVertexArrayObject, target: Target | null): void {
	bindTarget(gl, target);
	gl.bindVertexArray(vao);
	gl.drawArrays(gl.TRIANGLES, 0, 3);
}

export function bindTexture(gl: WebGL2RenderingContext, unit: number, texture: WebGLTexture, location: WebGLUniformLocation | null): void {
	gl.activeTexture(gl.TEXTURE0 + unit);
	gl.bindTexture(gl.TEXTURE_2D, texture);
	gl.uniform1i(location, unit);
}

/** Match the drawing buffer to the canvas's CSS size at a capped pixel ratio. */
export function fitCanvas(canvas: HTMLCanvasElement, maxRatio: number): void {
	const ratio = Math.min(devicePixelRatio || 1, maxRatio);
	const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
	const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
	if (canvas.width !== width) canvas.width = width;
	if (canvas.height !== height) canvas.height = height;
}

/** Integer hashes in [0, 1), the same on every GPU. */
export const GLSL_HASH = `
uint hash_u(uint x) {
	x ^= x >> 16; x *= 0x7feb352du;
	x ^= x >> 15; x *= 0x846ca68bu;
	x ^= x >> 16;
	return x;
}
float hash(ivec3 p) {
	uint h = hash_u(uint(p.x) ^ hash_u(uint(p.y) ^ hash_u(uint(p.z))));
	return float(h >> 8) * (1.0 / 16777216.0);
}`;

const BRIGHT = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uImage;
uniform vec2 uTexel;
uniform float uThreshold;
out vec4 outColor;
void main() {
	vec3 sum = vec3(0.0);
	for (int i = 0; i < 4; i++) {
		vec2 corner = vec2(float(i & 1), float(i >> 1)) * 2.0 - 1.0;
		vec3 color = texture(uImage, vUv + corner * uTexel).rgb;
		float peak = max(color.r, max(color.g, color.b));
		sum += color * max(peak - uThreshold, 0.0) / max(peak, 1e-4);
	}
	outColor = vec4(min(sum * 0.25, 8.0), 1.0);
}`;

const BLUR = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uImage;
uniform vec2 uStep;
out vec4 outColor;
void main() {
	vec3 sum = texture(uImage, vUv).rgb * 0.227027;
	sum += (texture(uImage, vUv + uStep * 1.384615).rgb + texture(uImage, vUv - uStep * 1.384615).rgb) * 0.316216;
	sum += (texture(uImage, vUv + uStep * 3.230769).rgb + texture(uImage, vUv - uStep * 3.230769).rgb) * 0.070270;
	outColor = vec4(sum, 1.0);
}`;

const COMPOSE = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
uniform sampler2D uImage;
uniform sampler2D uTight;
uniform sampler2D uWide;
uniform vec2 uGlow;
uniform float uVignette;
uniform float uKnee;
out vec4 outColor;
${GLSL_HASH}
void main() {
	vec3 col = texture(uImage, vUv).rgb + texture(uTight, vUv).rgb * uGlow.x + texture(uWide, vUv).rgb * uGlow.y;
	vec2 v = vUv - 0.5;
	col *= 1.0 - uVignette * dot(v, v);
	// Roll light past the knee off softly, and dither the rest so dark gradients keep no bands.
	vec3 over = max(col - uKnee, 0.0);
	col = min(col, uKnee) + (1.0 - uKnee) * (1.0 - exp(-over * 3.0));
	outColor = vec4(col + (hash(ivec3(gl_FragCoord.xy, 1)) - 0.5) / 255.0, 1.0);
}`;

export interface Finish {
	/** Brightness past which light glows, and the strength of its tight halo and its wide one. */
	threshold: number;
	glow: [number, number];
	/** How much the corners darken. */
	vignette: number;
	/** Brightness past which light rolls off; 1 keeps whites white. */
	knee: number;
}

/** The last pass: `image` on the canvas, its bright parts glowing. */
export function createFinish(gl: WebGL2RenderingContext, vao: WebGLVertexArrayObject): (image: Target, finish: Finish) => void {
	const bright = createProgram(gl, FULLSCREEN_VERTEX, BRIGHT);
	const blur = createProgram(gl, FULLSCREEN_VERTEX, BLUR);
	const compose = createProgram(gl, FULLSCREEN_VERTEX, COMPOSE);
	let levels: [Target, Target][] = [];
	const reduce = (from: Target, to: Target, threshold: number) => {
		gl.useProgram(bright.program);
		bindTexture(gl, 0, from.texture, bright.uniform('uImage'));
		gl.uniform2f(bright.uniform('uTexel'), 1 / from.width, 1 / from.height);
		gl.uniform1f(bright.uniform('uThreshold'), threshold);
		drawFullscreen(gl, vao, to);
	};
	const soften = ([image, scratch]: [Target, Target]) => {
		gl.useProgram(blur.program);
		for (const [from, to, x, y] of [
			[image, scratch, 1 / image.width, 0],
			[scratch, image, 0, 1 / image.height],
		] as const) {
			bindTexture(gl, 0, from.texture, blur.uniform('uImage'));
			gl.uniform2f(blur.uniform('uStep'), x, y);
			drawFullscreen(gl, vao, to);
		}
	};
	return (image, { threshold, glow, vignette, knee }) => {
		const sizes = [4, 16].map((scale) => [Math.ceil(image.width / scale), Math.ceil(image.height / scale)] as const);
		if (levels.length === 0 || levels[0][0].width !== sizes[0][0] || levels[0][0].height !== sizes[0][1]) {
			levels.flat().forEach((target) => destroyTarget(gl, target));
			levels = sizes.map(([w, h]) => [createTarget(gl, w, h), createTarget(gl, w, h)]);
		}
		const [tight, wide] = levels;
		reduce(image, tight[0], threshold);
		soften(tight);
		reduce(tight[0], wide[0], 0);
		soften(wide);
		soften(wide);
		gl.useProgram(compose.program);
		bindTexture(gl, 0, image.texture, compose.uniform('uImage'));
		bindTexture(gl, 1, tight[0].texture, compose.uniform('uTight'));
		bindTexture(gl, 2, wide[0].texture, compose.uniform('uWide'));
		gl.uniform2fv(compose.uniform('uGlow'), glow);
		gl.uniform1f(compose.uniform('uVignette'), vignette);
		gl.uniform1f(compose.uniform('uKnee'), knee);
		drawFullscreen(gl, vao, null);
	};
}

/**
 * Call `frame(seconds, dt)` on every animation frame while the canvas is on
 * screen and the page is visible.
 */
export function runLoop(canvas: HTMLCanvasElement, frame: (seconds: number, dt: number) => void): void {
	let visible = true;
	let handle = 0;
	let last = -1;
	const tick = (now: number) => {
		handle = 0;
		const seconds = now / 1000;
		const dt = last < 0 ? 1 / 60 : Math.min(seconds - last, 1 / 20);
		last = seconds;
		frame(seconds, dt);
		schedule();
	};
	const schedule = () => {
		if (!handle && visible && !document.hidden) handle = requestAnimationFrame(tick);
	};
	new IntersectionObserver((entries) => {
		visible = entries[entries.length - 1].isIntersecting;
		if (!visible) last = -1;
		schedule();
	}).observe(canvas);
	document.addEventListener('visibilitychange', () => {
		last = -1;
		schedule();
	});
	schedule();
}

/** A seeded random number generator (mulberry32). */
export function random(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}
