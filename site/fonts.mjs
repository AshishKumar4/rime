import { readFileSync } from 'node:fs';
import { fontProviders } from 'astro/config';

function latinFace(pkg, file) {
	const css = readFileSync(new URL(`./node_modules/${pkg}/${file}`, import.meta.url), 'utf8');
	const face = /\/\* [\w-]+-latin-[a-z]+-normal \*\/\s*@font-face\s*{([^}]*)}/.exec(css);
	if (!face) throw new Error(`${pkg}/${file} has no Latin face`);
	const property = (name) => new RegExp(`${name}:\\s*([^;]+);`).exec(face[1])[1].trim();
	return {
		src: [`${pkg}/files/${/url\(\.\/files\/([^)]+)\)/.exec(face[1])[1]}`],
		weight: property('font-weight'),
		style: 'normal',
		unicodeRange: property('unicode-range').split(','),
	};
}

const sans = ['ui-sans-serif', 'system-ui', 'sans-serif'];
const mono = ['ui-monospace', 'monospace'];

export const fonts = [
	['Geist Variable', '--font-geist', '@fontsource-variable/geist', 'wght.css', sans],
	['Geist Mono Variable', '--font-geist-mono', '@fontsource-variable/geist-mono', 'wght.css', mono],
].map(([name, cssVariable, pkg, file, fallbacks]) => ({
	provider: fontProviders.local(),
	name,
	cssVariable,
	fallbacks,
	options: { variants: [latinFace(pkg, file)] },
}));
