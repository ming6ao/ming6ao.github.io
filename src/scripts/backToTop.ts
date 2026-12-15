let lastVisible: boolean | null = null;
let ticking = false;

function handleScroll(): void {
  const root = document.documentElement;
  const container = document.getElementById("btt-btn-container");
  const progress = document.getElementById("progress-indicator");
  if (!container || !progress) return;

  const scrollTotal = root.scrollHeight - root.clientHeight;
  const scrollTop = root.scrollTop;
  const percent =
    scrollTotal > 0
      ? Math.min(100, Math.max(0, Math.floor((scrollTop / scrollTotal) * 100)))
      : 0;

  progress.style.setProperty(
    "background-image",
    `conic-gradient(var(--accent), var(--accent) ${percent}%, transparent ${percent}%)`
  );

  const isVisible = scrollTotal > 0 && scrollTop / scrollTotal > 0.3;

  if (isVisible !== lastVisible) {
    container.classList.toggle("opacity-100", isVisible);
    container.classList.toggle("translate-y-0", isVisible);
    container.classList.toggle("opacity-0", !isVisible);
    container.classList.toggle("translate-y-14", !isVisible);
    lastVisible = isVisible;
  }
}

window.addEventListener(
  "scroll",
  () => {
    if (ticking) return;
    ticking = true;
    window.requestAnimationFrame(() => {
      handleScroll();
      ticking = false;
    });
  },
  { passive: true }
);

export function initBackToTop(): void {
  const button = document.querySelector<HTMLButtonElement>(
    "[data-button='back-to-top']"
  );
  if (!button || button.dataset.bttBound === "true") return;

  button.dataset.bttBound = "true";
  button.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "auto" });
  });

  lastVisible = null;
  handleScroll();
}
