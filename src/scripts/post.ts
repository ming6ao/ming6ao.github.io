import { addHeadingLinks } from "./headingLinks";
import { initBackToTop } from "./backToTop";
import { attachCopyButtons } from "./copyCode";
import { initLightbox } from "./lightbox";
import { initScrollProgress } from "./progressBar";
import { initTooltips } from "./tooltips";

let initializedArticle: HTMLElement | null = null;

function setupPostPage(): void {
  const article = document.getElementById("article");
  if (!(article instanceof HTMLElement) || article === initializedArticle)
    return;
  initializedArticle = article;

  initScrollProgress();
  addHeadingLinks(article);
  initTooltips(article);
  attachCopyButtons(document);
  initLightbox();
  initBackToTop();
}

document.addEventListener("astro:page-load", setupPostPage);
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", setupPostPage, { once: true });
} else {
  setupPostPage();
}
