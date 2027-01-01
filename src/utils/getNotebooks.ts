export type Notebook = {
  path: string;
  title: string;
  summary: string;
  colabUrl: string;
  githubUrl: string;
};

type NotebookCell = {
  cell_type?: string;
  source?: string | string[];
};

type NotebookJson = {
  cells?: NotebookCell[];
};

const notebookFiles = import.meta.glob<string>("/notebooks/**/*.ipynb", {
  eager: true,
  query: "?raw",
  import: "default",
});

function cleanInlineMarkdown(text: string) {
  return text
    .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/<[^>]+>/g, "")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function getFirstMarkdownSource(notebook: NotebookJson) {
  const cell = notebook.cells?.find(cell => cell.cell_type === "markdown");
  if (!cell?.source) return "";
  return Array.isArray(cell.source) ? cell.source.join("") : cell.source;
}

function getTitle(lines: string[], fallback: string) {
  const heading = lines.find(line => /^#\s+/.test(line.trim()));
  return heading ? cleanInlineMarkdown(heading.replace(/^#\s+/, "")) : fallback;
}

function getSummary(lines: string[], titleLineIndex: number) {
  const paragraph: string[] = [];

  for (let index = titleLineIndex + 1; index < lines.length; index++) {
    const line = lines[index].trim();

    if (!line) {
      if (paragraph.length > 0) break;
      continue;
    }

    if (paragraph.length === 0) {
      const isSkippable =
        line.startsWith("#") ||
        line.startsWith("[![") ||
        line.startsWith("![") ||
        line.startsWith("<") ||
        line.startsWith("|") ||
        line.startsWith("```") ||
        line.startsWith(">") ||
        /^([-*+]|\d+\.)\s/.test(line);

      if (isSkippable) continue;
    }

    paragraph.push(line);
  }

  return cleanInlineMarkdown(paragraph.join(" "));
}

function extractNotebook(
  filePath: string,
  source: string,
  repoUrl: string
): Notebook {
  const notebook = JSON.parse(source) as NotebookJson;
  const cellSource = getFirstMarkdownSource(notebook);
  const lines = cellSource.split(/\r?\n/);
  const fallbackTitle =
    filePath
      .split("/")
      .pop()
      ?.replace(/\.ipynb$/, "") ?? "";
  const titleLineIndex = lines.findIndex(line => /^#\s+/.test(line.trim()));
  const title = getTitle(lines, fallbackTitle);
  const summary = titleLineIndex >= 0 ? getSummary(lines, titleLineIndex) : "";

  const path = filePath.replace(/^\/+/, "");
  const encodedPath = path.split("/").map(encodeURIComponent).join("/");
  const repoBase = repoUrl.replace(/\/+$/, "").replace(/\.git$/, "");
  const githubUrl = `${repoBase}/blob/main/${encodedPath}`;
  const colabUrl = githubUrl.replace(
    /^https:\/\/github\.com\//,
    "https://colab.research.google.com/github/"
  );

  return { path, title, summary, colabUrl, githubUrl };
}

export function getNotebooks(repoUrl: string): Notebook[] {
  return Object.entries(notebookFiles)
    .map(([filePath, source]) => extractNotebook(filePath, source, repoUrl))
    .sort((a, b) => a.title.localeCompare(b.title, "en", { numeric: true }));
}
