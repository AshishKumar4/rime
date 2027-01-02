// The scenes on the capability cards, started as their section comes near. A browser
// without WebGL2 gets the same scenes drawn flat on the same canvases instead.

import { followTheme, nextPaint, theme, type Field } from '../hero/hero';

/** What draws the cards, in the page's theme. */
export interface Stage extends Field {
	add(canvas: HTMLCanvasElement): void;
}

export async function startCards(canvases: HTMLCanvasElement[]): Promise<void> {
	const { openStage } = await import('./stage');
	const stage = openStage(theme()) ?? (await import('./sketch')).openSketches(theme());
	followTheme(stage);
	// One at a time, so no frame compiles more than one shader.
	for (const canvas of canvases) {
		stage.add(canvas);
		await nextPaint();
	}
}
