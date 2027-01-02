// The landing page's hero: rime growing on a window until it spells "rime",
// started after the page has painted. Without a GPU to draw it the hero shows its
// still frame instead (src/styles/landing.css); with reduced motion the shader
// draws the frozen pane once.

export type Theme = 'dark' | 'light';

/** A running drawing, which follows the page's color theme. */
export interface Field {
	setTheme(theme: Theme): void;
}

export const theme = (): Theme => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');

/** Keep `field` in the page's theme as a reader switches it. */
export function followTheme(field: Field): void {
	new MutationObserver(() => field.setTheme(theme())).observe(document.documentElement, { attributeFilter: ['data-theme'] });
}

/** Resolves once the browser has painted again. */
export function nextPaint(): Promise<void> {
	return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
}

export async function startHero(hero: HTMLElement): Promise<void> {
	await nextPaint();
	const canvas = hero.querySelector<HTMLCanvasElement>('canvas')!;
	const family = getComputedStyle(document.documentElement).getPropertyValue('--rime-font-display').trim() || 'sans-serif';
	// Load the first family only: a fallback face such as local("Arial") may be missing and fail the whole load.
	const face = family.split(',')[0];
	try {
		const [{ startFrost }] = await Promise.all([
			import('./frost'),
			document.fonts.load(`650 100px ${face}`, 'rime').catch(() => undefined),
		]);
		const field = startFrost(hero, canvas, 'rime', family, theme());
		if (field) {
			hero.dataset.mode = 'live';
			followTheme(field);
			return;
		}
	} catch (error) {
		console.error(error);
	}
	hero.dataset.mode = 'still';
}
