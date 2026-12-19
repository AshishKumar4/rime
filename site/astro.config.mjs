import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';
import starlightLinksValidator from 'starlight-links-validator';
import { fonts } from './fonts.mjs';

export default defineConfig({
	site: 'https://rime.dewml.dev',
	fonts,
	trailingSlash: 'always',
	markdown: {
		remarkPlugins: [remarkMath],
		rehypePlugins: [rehypeKatex],
	},
	integrations: [
		starlight({
			title: 'Rime',
			description:
				'Formally verified GPU compiler in safe Rust and Lean 4: typed e-graphs, exact MILP extraction, verified schedules, native PTX codegen, and an eventual XLA replacement.',
			logo: { src: './src/assets/logo.svg' },
			favicon: '/favicon.svg',
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/AshishKumar4/rime' }],
			lastUpdated: false,
			pagination: true,
			tableOfContents: { minHeadingLevel: 2, maxHeadingLevel: 3 },
			customCss: ['katex/dist/katex.min.css', './src/styles/theme.css'],
			expressiveCode: {
				themes: ['vitesse-dark', 'vitesse-light'],
				useStarlightUiThemeColors: true,
				styleOverrides: {
					borderRadius: '0.5rem',
					codeFontFamily: 'var(--rime-font-mono)',
					codeFontSize: '0.8125rem',
					codeLineHeight: '1.65',
					uiFontFamily: 'var(--rime-font)',
				},
				defaultProps: { wrap: false },
			},
			components: {
				Head: './src/components/starlight/Head.astro',
				Header: './src/components/starlight/Header.astro',
			},
			head: [
				{ tag: 'meta', attrs: { name: 'theme-color', content: '#08111a', media: '(prefers-color-scheme: dark)' } },
				{ tag: 'meta', attrs: { name: 'theme-color', content: '#fbfdff', media: '(prefers-color-scheme: light)' } },
			],
			sidebar: [
				{
					label: 'Tutorials',
					items: [
						{ label: 'Canonical graphs & hardware pricing', slug: 'tutorials/first-graph' },
						{ label: 'Verified e-graph & MILP extraction', slug: 'tutorials/verified-extraction' },
						{ label: 'Using Rime from AI agents', slug: 'tutorials/agent-workflow' },
					],
				},
				{
					label: 'Guides',
					items: [
						{ label: 'Architecture & crate boundaries', slug: 'guides/architecture' },
						{ label: 'Formal verification (Lean 4, Kani, Miri)', slug: 'guides/verification' },
						{ label: 'Roadmap toward replacing XLA', slug: 'guides/replacing-xla' },
					],
				},
				{
					label: 'Reference',
					items: [
						{ label: 'Crates, targets, and Python API', slug: 'reference/crates-and-targets' },
					],
				},
			],
			plugins: [
				starlightLinksValidator({
					errorOnFallbackPages: true,
					errorOnInconsistentLocale: true,
					errorOnInvalidHashes: true,
					errorOnLocalLinks: true,
				}),
			],
		}),
	],
});
