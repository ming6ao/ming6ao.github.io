# Writing posts

Posts are Markdown or MDX files in `src/content/posts/`. The file name determines
the URL, so name files with lowercase words separated by hyphens. Use `.md` for
standard posts and `.mdx` when importing interactive Astro components.

## Creating a post

```yaml
---
title: "Scaled Dot-Product Attention, Step by Step"
pubDatetime: 2026-10-01T19:00:00-07:00
description: "A worked walkthrough of scaled dot-product attention with a minimal PyTorch implementation."
status: published
tags:
  - transformers
  - attention
---
```

Only `title`, `pubDatetime`, and `description` are required. Always include a
timezone offset such as `-07:00`, otherwise the date is read as UTC.

If you use Visual Studio Code, type `template` in a Markdown file to insert a post
skeleton from `.vscode/blog.code-snippets`.

## Frontmatter reference

| Field          | Type    | Required | Description                                                                                      |
| -------------- | ------- | -------- | ------------------------------------------------------------------------------------------------ |
| `title`        | string  | Yes      | Post title, used in the browser tab, cards, and social previews.                                 |
| `description`  | string  | Yes      | One or two sentences for search results and summaries.                                           |
| `pubDatetime`  | date    | Yes      | Publication timestamp as an ISO 8601 string with an offset.                                      |
| `modDatetime`  | date    | No       | Last update. When later than `pubDatetime`, an "Updated" label appears.                          |
| `status`       | string  | No       | `published` (default) or `draft`. See below.                                                     |
| `tags`         | array   | No       | Labels shown on cards and post pages and included in structured data keywords. Defaults to `[]`. |
| `author`       | string  | No       | Defaults to the site author.                                                                     |
| `ogImage`      | image   | No       | Overrides the generated social preview image.                                                    |
| `canonicalURL` | string  | No       | Set only if the post was first published elsewhere (the original URL).                           |
| `hideEditPost` | boolean | No       | Hides the "Edit page" link for this post.                                                        |
| `timezone`     | string  | No       | Overrides the display timezone for this post's dates.                                            |

## URLs, status, and scheduling

| File                                    | URL                        |
| --------------------------------------- | -------------------------- |
| `src/content/posts/attention.md`        | `/posts/attention/`        |
| `src/content/posts/papers/attention.md` | `/posts/papers/attention/` |

Subdirectories become path segments, and a file or directory starting with an
underscore is ignored.

- `status: draft` marks a post as a draft. Draft posts are still built and
  listed, and their cards and pages show a Draft label. Set `status: published`
  to remove the label.
- A `pubDatetime` in the future keeps a post out of the production build until
  that time, while the development server still shows it for previewing.

The home page and post list sort by `modDatetime` when present, otherwise by
`pubDatetime`, newest first.

Reading time is estimated from the post body at roughly 200 words per minute and
shown on cards and post headers. No frontmatter field is needed.

## Table of contents

A table of contents is generated automatically from the post's level-two and
level-three headings. Posts with at least two such headings show a sticky sidebar
on the left side of the article on large screens and a collapsible "On this
page" panel above the article on smaller screens. Do not add a manual
`Table of contents` heading.

## Mathematics

Mathematics renders to HTML at build time with KaTeX, so there is no client-side
math script. Inline math uses single dollar signs and display math uses double
dollar signs.

```markdown
The scaling factor is $\sqrt{d_k}$.

$$
\text{Attention}(Q, K, V)
= \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$
```

Escape a literal dollar sign as `\$`. Display equations wider than the column
scroll horizontally.

## Code

Fence code with a language for highlighting. Add `file=` to show a file name
header.

````markdown
```python file=attention.py
scores = query @ key.transpose(-2, -1)
```
````

Shiki notation comments control emphasis, using the comment syntax of the
language.

| Notation             | Effect                                              |
| -------------------- | --------------------------------------------------- |
| `[!code highlight]`  | Highlights the line.                                |
| `[!code ++]`         | Marks the line as added, with a green background.   |
| `[!code --]`         | Marks the line as removed, with a red background.   |
| `[!code word:token]` | Highlights every occurrence of `token` on the line. |

The notation comment is removed from the rendered output.

## Diagrams

Fence a diagram with `mermaid`. Diagrams render in the browser.

````markdown
```mermaid
flowchart LR
  X["Input"] --> A["Attention"]
  A --> O["Output"]
```
````

Flowcharts, sequence diagrams, class diagrams, state diagrams, entity
relationship diagrams, Gantt charts, and timelines are supported. See the
[Mermaid documentation](https://mermaid.js.org/intro/) for syntax.

## Callouts

Callouts use the Obsidian blockquote syntax.

```markdown
> [!NOTE]
> Useful context.

> [!WARNING] A custom title
> Something that can go wrong.
```

Common types are `NOTE`, `TIP`, `IMPORTANT`, `WARNING`, `CAUTION`, `INFO`,
`SUCCESS`, `QUESTION`, `EXAMPLE`, and `QUOTE`. Append `-` to start a callout
collapsed, or `+` to start it open.

On wide screens, callouts and Markdown footnotes render in the right margin
instead of the text column. On smaller screens, they stay inline. Use standard
Markdown footnote syntax for a short note, and use a callout for a definition,
an explanation, or a reference. The `DEFINITION`, `EXPLANATION`, and `REFERENCE`
types are reserved for those margin notes. Define each technical term when it
first appears.

For inline abbreviations and technical terms, wrap the first occurrence in
`<abbr title="...">...</abbr>`:

```markdown
<abbr title="Time to first token: latency from request start until the first streamed output token.">TTFT</abbr>
```

The post script upgrades `abbr[title]` into an accessible hover and focus
tooltip. Keep each definition to one or two sentences.

## Images

**Relative to the post.** Place the image beside the post and reference it
relatively. Astro optimizes it and converts it to a modern format.

```markdown
![Attention diagram](./attention-diagram.png)
```

**In `public/`.** Files there are copied to the site root unchanged. Reference
them with an absolute path. This skips optimization, which suits files that are
already compressed.

```markdown
![Diagram](/images/attention-diagram.png)
```

A path such as `/src/assets/images/foo.png` will not resolve in Markdown.

If a plot already carries the same information as a table, show the plot and
omit the table. Extend the plot when a few extra labels or axes are needed, and
keep the full numeric table in the notebook output instead.

## Citations

Every post page includes a collapsible "Cite this post" block with a BibTeX
entry generated from the title, author, publication year, and URL. No extra
frontmatter is needed.

## Interactive components

Interactive content uses vanilla Astro components with scoped styles and
scripts. Put reusable components in `src/components/interactive/` and import
them from an `.mdx` post:

```mdx
---
title: "My post"
pubDatetime: 2026-10-10T20:30:00-07:00
description: "A post with an interactive figure."
---

import MyExplorer from "@/components/interactive/MyExplorer.astro";

<MyExplorer />
```

Components placed at the top level of a post can use the `article-breakout`
class, along with `not-prose`, to span the full article column instead of the
narrower text measure. Keep a readable static fallback in the markup, give
controls accessible labels, and initialize any client script on
`astro:page-load` so it continues to work across client-side navigation.

## Runnable notebooks

Runnable companion notebooks live in `notebooks/` and are linked from the post.
For a single notebook, use the official Colab badge:

```markdown
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/bitwise-determinism-llm-inference.ipynb)
```

When a post has multiple notebooks, use styled action buttons with a short
runtime or hardware hint:

```html
<div class="notebook-actions" role="group" aria-label="Companion notebooks">
  <a
    class="notebook-button"
    href="https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4.ipynb"
    target="_blank"
    rel="noopener noreferrer"
    ><span class="notebook-button-title">Open simulation notebook ↗</span
    ><span class="notebook-button-meta">CPU-only · runs in seconds</span></a
  >
  <a
    class="notebook-button"
    href="https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/continuous-batching-t4-benchmark.ipynb"
    target="_blank"
    rel="noopener noreferrer"
    ><span class="notebook-button-title">Open benchmark notebook ↗</span
    ><span class="notebook-button-meta">One T4 · about 5–10 minutes</span></a
  >
</div>
```

Keep notebooks self-contained and CPU-only where possible, using packages already
available in Colab such as NumPy and PyTorch. Execute all cells before committing
so outputs are visible on GitHub, and update the notebook whenever the post's
code changes.

## Layout

The post page has a table of contents on the left, the article in the center, and
margin notes on the right on wide screens. On smaller screens, the table of
contents collapses above the article and notes stay inline. Site metadata lives
in frontmatter; the header and footer are intentionally compact.

## Publishing checklist

1. Give the post a clear `title`, `description`, and `tags`, and set
   `status: published` (or leave the default).
2. Run `npm run build` and check for errors.
3. Run `npm run preview` and read the post at
   `http://localhost:4321/posts/<slug>/`, including any math, diagrams, and the
   table of contents.
4. Commit and push to `main`.
