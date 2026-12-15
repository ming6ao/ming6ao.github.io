export function addHeadingLinks(article: HTMLElement): void {
  const headings = Array.from(
    article.querySelectorAll<HTMLHeadingElement>("h2, h3, h4, h5, h6")
  );

  for (const heading of headings) {
    if (heading.querySelector(".heading-link")) continue;

    heading.classList.add("group");
    const link = document.createElement("a");
    link.className =
      "heading-link text-muted-foreground hover:text-accent ms-2 no-underline opacity-60 transition-opacity hover:opacity-100 md:opacity-0 md:group-hover:opacity-100 md:focus-visible:opacity-100";
    link.href = `#${heading.id}`;
    link.setAttribute(
      "aria-label",
      `Link to section: ${heading.textContent?.trim() ?? ""}`
    );

    const span = document.createElement("span");
    span.setAttribute("aria-hidden", "true");
    span.textContent = "#";
    link.appendChild(span);
    heading.appendChild(link);
  }
}
