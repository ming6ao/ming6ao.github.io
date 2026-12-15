const PROGRESS_ID = "reading-progress";
let scrollBound = false;
let bar: HTMLDivElement | null = null;

function updateProgress(): void {
  if (!bar) return;
  const doc = document.documentElement;
  const max = doc.scrollHeight - doc.clientHeight;
  const percent =
    max > 0 ? Math.min(100, Math.max(0, (doc.scrollTop / max) * 100)) : 0;
  bar.style.width = `${percent}%`;
}

export function initScrollProgress(): void {
  const existing = document.getElementById(PROGRESS_ID);
  if (existing) {
    bar = existing.querySelector<HTMLDivElement>(".progress-bar");
    return;
  }

  const container = document.createElement("div");
  container.id = PROGRESS_ID;
  container.className =
    "pointer-events-none fixed inset-x-0 top-0 z-40 h-0.5 bg-transparent";
  container.setAttribute("aria-hidden", "true");

  const newBar = document.createElement("div");
  newBar.className =
    "progress-bar bg-accent h-full w-0 transition-[width] duration-75 ease-out motion-reduce:transition-none";
  container.appendChild(newBar);
  document.body.appendChild(container);
  bar = newBar;

  updateProgress();

  if (!scrollBound) {
    scrollBound = true;
    let ticking = false;

    window.addEventListener(
      "scroll",
      () => {
        if (ticking) return;
        ticking = true;
        window.requestAnimationFrame(() => {
          updateProgress();
          ticking = false;
        });
      },
      { passive: true }
    );
    window.addEventListener("resize", updateProgress, { passive: true });
  }
}
