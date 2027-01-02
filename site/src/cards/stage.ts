// Draws every card with one WebGL2 context off the page. A browser keeps only a
// handful of contexts alive, so the cards copy their frames from this one instead of
// each holding its own, and a card keeps its last frame if the browser takes the
// context away. A card draws while it is on screen; with reduced motion, or a CPU
// standing in for the GPU, it draws one still.

import {
	FULLSCREEN_VERTEX,
	createFinish,
	createProgram,
	createTarget,
	destroyTarget,
	drawFullscreen,
	fitCanvas,
	isSoftware,
	prefersReducedMotion,
	runLoop,
	type Target,
} from '../hero/gl';
import type { Theme } from '../hero/hero';
import type { Stage } from './cards';
import { LOOKS, WIDTH, setLook } from './look';
import { SCENES } from './scenes';

const MAX_RATIO = 2;
const FRAME = 1 / 65; // seconds: every refresh of a 60 Hz screen, every other one of a 120 Hz screen

export function openStage(start: Theme): Stage | null {
	const surface = document.createElement('canvas');
	const gl = surface.getContext('webgl2', { alpha: false, antialias: false, depth: false, stencil: false });
	if (!gl?.getExtension('EXT_color_buffer_float')) return null;
	const still = prefersReducedMotion() || isSoftware(gl);
	const vao = gl.createVertexArray()!;
	const finish = createFinish(gl, vao);
	const redraws: (() => void)[] = [];
	let look = LOOKS[start];
	let image: Target | null = null;

	return {
		add(canvas) {
			const scene = SCENES[canvas.dataset.scene!];
			const program = createProgram(gl, FULLSCREEN_VERTEX, scene.fragment);
			const page = canvas.getContext('2d', { alpha: false })!;
			let clock = still ? scene.still : 0;
			// Where the pointer is over the card, from -1 to 1 each way, and how near it is, eased toward where it went.
			const goal = { x: 0, y: 0, near: 0 };
			const lean = { ...goal };

			const draw = () => {
				if (gl.isContextLost()) return;
				fitCanvas(canvas, MAX_RATIO);
				const { width, height } = canvas;
				if (image?.width !== width || image.height !== height) {
					if (image) destroyTarget(gl, image);
					image = createTarget(gl, width, height);
					surface.width = width;
					surface.height = height;
				}
				// A scene is drawn for a card WIDTH wide. A narrower card shrinks it, a wider one shows more at its sides.
				const zoom = Math.min(1, canvas.clientWidth / WIDTH);
				const halfWidth = canvas.clientWidth / 2 / zoom;
				const halfHeight = canvas.clientHeight / 2 / zoom;
				gl.useProgram(program.program);
				gl.uniform2f(program.uniform('uHalf'), halfWidth, halfHeight);
				gl.uniform1f(program.uniform('uPixel'), (2 * halfHeight) / height);
				gl.uniform3f(program.uniform('uPointer'), lean.x * halfWidth, lean.y * halfHeight, lean.near);
				setLook(gl, program, look, clock);
				if (scene.points) gl.uniform3fv(program.uniform('uPoints'), scene.points(clock));
				drawFullscreen(gl, vao, image);
				finish(image, look.palette.finish);
				page.drawImage(surface, 0, 0);
			};

			redraws.push(draw);
			new ResizeObserver(draw).observe(canvas);
			if (still) return;
			const card = canvas.closest<HTMLElement>('[data-card]')!;
			card.addEventListener('pointermove', (event) => {
				const box = canvas.getBoundingClientRect();
				goal.x = Math.min(1, Math.max(-1, (2 * (event.clientX - box.left)) / box.width - 1));
				goal.y = Math.min(1, Math.max(-1, 1 - (2 * (event.clientY - box.top)) / box.height));
				goal.near = 1;
			}, { passive: true });
			card.addEventListener('pointerleave', () => (goal.near = 0));
			let passed = 0;
			runLoop(canvas, (_, dt) => {
				passed += dt;
				if (passed < FRAME) return;
				clock += passed;
				const ease = 1 - Math.exp(-passed * 5);
				passed = 0;
				lean.x += (goal.x - lean.x) * ease;
				lean.y += (goal.y - lean.y) * ease;
				lean.near += (goal.near - lean.near) * ease;
				draw();
			});
		},
		setTheme(next) {
			look = LOOKS[next];
			for (const redraw of redraws) redraw();
		},
	};
}
