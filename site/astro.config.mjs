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
				'Formally verified GPU tensor compiler and runtime in Rust: CuTe layout algebra, typed e-graph and MILP fusion, direct Ampere/Hopper/Blackwell PTX with a unified SSA optimizer, XLA:GPU pass, and a standalone CUDA PJRT plugin.',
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
				Hero: './src/components/starlight/Hero.astro',
				PageTitle: './src/components/starlight/PageTitle.astro',
				Sidebar: './src/components/starlight/Sidebar.astro',
			},
			head: [
				{ tag: 'meta', attrs: { name: 'theme-color', content: '#08111a', media: '(prefers-color-scheme: dark)' } },
				{ tag: 'meta', attrs: { name: 'theme-color', content: '#fbfdff', media: '(prefers-color-scheme: light)' } },
			],
			sidebar: [
				{
					label: 'Tutorials',
					items: [
						{ label: 'Canonical graphs and hardware pricing', slug: 'tutorials/first-graph' },
						{ label: 'E-graph fusion and MILP extraction', slug: 'tutorials/verified-extraction' },
						{ label: 'Driving Rime from scripts and agents', slug: 'tutorials/agent-workflow' },
					],
				},
				{
					label: 'Guides',
					items: [
						{ label: 'Architecture and compiler pipeline', slug: 'guides/architecture' },
						{ label: 'CuTe layout algebra and TiledProgram', slug: 'guides/cute-layouts-and-schedules' },
						{ label: 'E-graphs, MILP, and optimality certificates', slug: 'guides/egraph-milp-optimality' },
						{ label: 'Physics-bounded cost model and calibration', slug: 'guides/cost-model-calibration' },
						{ label: 'Verification and checks', slug: 'guides/verification' },
						{ label: 'Stage 5 XLA pass and Stage 6 CUDA graphs', slug: 'guides/replacing-xla' },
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
