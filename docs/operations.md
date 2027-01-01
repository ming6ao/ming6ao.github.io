# Operations

Everything needed to run, configure, publish, and maintain the site. For authoring
posts, see [Writing posts](writing-posts.md).

## Setup

Node.js 22.12.0 or newer is required, declared in the `engines` field of
`package.json`. Then:

```bash
npm install     # install dependencies
npm run dev     # start the dev server at http://localhost:4321
```

Use `npm ci` instead of `npm install` for a reproducible install that matches the
lock file exactly.

## Building and previewing

```bash
npm run build     # type-check and build into dist/
npm run preview   # serve the production build at http://localhost:4321
```

`npm run build` runs `astro check` for type checking, then `astro build`, which
writes the static site to `dist/`. That directory is ignored by Git; the site is
built during deployment.

The development server hides drafts but shows future-dated posts.

Run `npm run sync` to regenerate the Astro content types after changing a
collection schema.

## Checks

```bash
npm run lint          # ESLint
npm run format        # rewrite files with Prettier
npm run format:check  # verify formatting without writing
```

Run `npm run lint && npm run format:check && npm run build` before pushing. This
is what the automated checks and the deployment do.

Formatting is configured in `.prettierignore` as an allowlist: only `src/`,
`public/`, `docs/`, `.github/`, `.vscode/`, and the root configuration files are
formatted. Add a path to that file if you want it covered.

## Configuration

Most settings live in `astro-paper.config.ts`.

### Site

| Field                | Description                                                       |
| -------------------- | ----------------------------------------------------------------- |
| `url`                | Deployed origin, used for canonical links and the sitemap.        |
| `title`              | Site name used in metadata and as the default header title.       |
| `headerTitle`        | Longer title shown in the header. Defaults to `title`.            |
| `tagline`            | Short focus label shown on cards and OG images.                   |
| `description`        | Default description for pages that do not set their own.          |
| `author`             | Default post author.                                              |
| `repo`               | Source repository URL, used for notebook, source, and edit links. |
| `ogImage`            | Fallback social image in `public/`. Defaults to `default-og.jpg`. |
| `lang`, `timezone`   | Language and display timezone. Default to `en` and `UTC`.         |
| `dir`                | Text direction. Defaults to `ltr`.                                |
| `googleVerification` | Google Search Console verification value.                         |

### Posts and features

`posts.perPage` controls how many posts appear on each page of the home page.
`posts.scheduledPostMargin` sets the window in milliseconds within which a
future-dated post becomes visible.

`features` toggles `dynamicOgImage` (a generated social image per post) and
`editPost`. The `editPost.url` value is prefixed to each
post's path to build its "Edit page" link. The fallback `public/default-og.jpg`
matches the generated `/og.png` card; re-export it if the branding changes.

The site is intentionally light-only. There is no theme toggle or dark palette.

### Social and share links

Both arrays reference an icon by `name`, matching a file in
`src/assets/icons/socials/`. Available icons are `github`, `x`, `linkedin`,
`mail`, and `telegram`. The `github` entry in `socials` is the single source for
the GitHub profile URL used by the header, structured data, and author metadata.

```ts
socials: [
  { name: "github", url: "https://github.com/ming6ao" },
  { name: "x", url: "https://x.com/ming0gao" },
],
shareLinks: [{ name: "x", url: "https://x.com/intent/post?url=" }],
```

### Theme and typography

The palette is light-only and defined as CSS custom properties in
`src/styles/theme.css`. Change `--accent` to restyle links and focus states, or
`--background`, `--foreground`, `--muted`, and `--border` for the base palette.
The tokens are registered with Tailwind, so utilities such as `text-accent` and
`font-mono` follow automatically.

Body text and headings use IBM Plex Sans; code, metadata, labels, and diagrams
use Google Sans Code. Both fonts are configured in the `fonts` array in
`astro.config.ts` and preloaded in `src/layouts/Layout.astro`.
`src/styles/typography.css` overrides the prose styles: headings, links, tables,
code blocks, and math display.

### Navigation and wording

The header shows `site.headerTitle` beside the primary navigation: Blogs,
Notebooks, GitHub, and X. The GitHub and X links come from `socials`. To add a
section, create the page under `src/pages/`, add a label to
`src/i18n/lang/en.ts`, and add a link in `src/components/Header.astro`.

The `/notebooks/` page is generated at build time from the `.ipynb` files under
`notebooks/`. New notebooks appear there automatically, with links to Colab and
GitHub.

All interface text, including navigation labels and accessibility strings, is
in `src/i18n/lang/en.ts`. The footer is a compact single row with the
copyright, license notes, and source repository link.

The site deliberately has no search, archive, or tag pages. Posts are listed on
the Blogs home page, newest first, with pagination. Tags are frontmatter metadata:
they render as labels on cards and post pages and are included in structured data
keywords.

### Post scripts

Post page interactions live in `src/scripts/` and are wired up by `post.ts` on
`astro:page-load` so they survive View Transitions: reading progress, heading
anchor links, code copy buttons, the image lightbox, and the back-to-top button.
They rely on the markup hooks `#article`, `pre`, `.heading-link`, and
`[data-button='back-to-top']`.

### Environment variables

Only variables declared in `astro.config.ts` are readable. Create a `.env` file
locally, or add the variable as a repository variable under **Settings → Secrets
and variables → Actions → Variables** for the deployed build.

| Variable                          | Purpose                                                         |
| --------------------------------- | --------------------------------------------------------------- |
| `PUBLIC_GOOGLE_SITE_VERIFICATION` | Google Search Console verification, overrides the config field. |

## Deployment

Any push to `main` starts `.github/workflows/deploy.yml`, which installs
dependencies with `npm ci`, runs `npm run build`, uploads `dist/` as a Pages
artifact, and publishes it. Publication is atomic, so readers never see a
half-written site.

`.github/workflows/ci.yml` runs on pull requests and performs the same checks
without deploying.

### One-time setup

Set **Settings → Pages → Source** to **GitHub Actions**. If it is left on
"Deploy from a branch", the deploy job fails. To publish without changing files,
use **Actions → Deploy to GitHub Pages → Run workflow**.

### Custom domain

1. Add a `CNAME` file to `public/` containing only the domain.
2. Enter the same domain under **Settings → Pages → Custom domain**.
3. Create the DNS record GitHub requests: a `CNAME` record to `ming6ao.github.io`
   for a subdomain, or `A` records for an apex domain.
4. Enable **Enforce HTTPS** once the check passes.
5. Update `site.url` in `astro-paper.config.ts` so canonical links and the
   sitemap match the new address.

### Rollbacks

The published site reflects the latest commit on `main`. To undo a change, revert
the commit and push, which triggers a normal deployment. Re-running an older
workflow run also republishes that run's artifact, which helps when the build
itself is broken.

## Maintenance

Update dependencies in order of risk, checking the build after each step:

```bash
npm outdated        # see what is behind
npm update          # patch and minor updates
npx astro upgrade   # Astro itself, read the printed upgrade guide
```

After any update, run `npm run lint && npm run format:check && npm run build` and
open `npm run preview`. The parts most likely to break are math rendering, Mermaid
diagrams, callouts, and the code highlighting transformers. Commit `package.json`
and `package-lock.json` together so the deployment's `npm ci` stays in sync.

Node versions are declared in three places and should be raised together:
`engines` in `package.json`, and the `node-version` in both workflow files.

### Content over time

- **Revise a post.** Update the body and set `modDatetime` so the list pages
  reorder and an "Updated" label appears.
- **Mark a post as a draft.** Set `status: draft`; the post stays visible and
  its card and page show a Draft label. Set `status: published` to remove the
  label.
- **Rename a post.** This changes its URL and breaks existing links. Prefer adding
  a redirect over renaming something already shared.

## Troubleshooting

**The dev server reports the port is in use.** Use a different port with
`npm run astro -- dev --port 4322`.

**Frontmatter changes have no effect.** Types are cached in `.astro/`. Stop the
server, run `npm run sync`, and start it again.

**The build fails on a missing image or module.** A referenced file does not
exist, or uses a path that does not resolve. The error names the file.

**`npm ci` fails with a lock file out of sync.** `package.json` and
`package-lock.json` disagree. Run `npm install`, commit the updated lock file, and
push.

**The build fails remotely but works locally.** The workflow uses Node.js 24 and a
clean checkout. Reproduce with:

```bash
rm -rf node_modules dist .astro
npm ci && npm run build
```

**A post returns 404 after publishing.** Check that its `pubDatetime` is not in
the future. Draft posts remain visible and are marked with a Draft label.

**The deploy job fails with a permissions error.** Confirm **Settings → Pages →
Source** is set to **GitHub Actions**.

**The live site shows old content.** Deployments take a moment to propagate and
browsers cache aggressively. Wait, hard-refresh, and confirm the run for the
intended commit succeeded under **Actions**.
