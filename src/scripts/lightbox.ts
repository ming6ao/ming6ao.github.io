let activeClose: (() => void) | null = null;
let swapBound = false;
let boundArticle: HTMLElement | null = null;

function prefersReducedMotion(): boolean {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function initLightbox(): void {
  if (!swapBound) {
    swapBound = true;
    document.addEventListener("astro:before-swap", () => {
      activeClose?.();
    });
  }

  const articleEl = document.getElementById("article");
  if (!(articleEl instanceof HTMLElement) || articleEl === boundArticle) return;
  boundArticle = articleEl;
  const article = articleEl;

  let overlay: HTMLDivElement | null = null;
  let lastFocused: HTMLElement | null = null;

  // Defer attribute mutations so they don't push the LCP timestamp.
  // Event listeners below use delegation and don't need the attributes to exist yet.
  requestAnimationFrame(() => {
    const images = Array.from(article.querySelectorAll("img"));
    for (const image of images) {
      if (image.closest("a")) continue;
      image.setAttribute("role", "button");
      image.setAttribute("tabindex", "0");
      image.setAttribute("aria-haspopup", "dialog");
      image.setAttribute(
        "aria-label",
        image.alt ? `Zoom image: ${image.alt}` : "Zoom image"
      );
    }
  });

  function open(src: string, alt: string, trigger: Element | null): void {
    if (overlay) return;
    lastFocused =
      trigger instanceof HTMLElement
        ? trigger
        : document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null;

    const overlayEl = document.createElement("div");
    overlay = overlayEl;
    overlayEl.setAttribute("role", "dialog");
    overlayEl.setAttribute("aria-modal", "true");
    overlayEl.setAttribute(
      "aria-label",
      alt ? `Image preview: ${alt}` : "Image preview"
    );
    overlayEl.className =
      "fixed inset-0 z-50 flex cursor-zoom-out items-center justify-center bg-black/70 opacity-0 backdrop-blur-sm transition-opacity duration-200 motion-reduce:transition-none";

    const closeButton = document.createElement("button");
    closeButton.type = "button";
    closeButton.setAttribute("aria-label", "Close image preview");
    closeButton.className =
      "absolute end-4 top-4 cursor-pointer rounded p-2 text-3xl leading-none text-white";
    closeButton.innerHTML = "&#10005;";
    closeButton.addEventListener("click", close);

    const image = document.createElement("img");
    image.src = src;
    image.alt = "";
    image.className =
      "max-h-[90dvh] max-w-[90dvw] cursor-default object-contain";

    overlayEl.append(closeButton, image);

    let currentScale = 1;
    let translateX = 0;
    let translateY = 0;
    let initialDist = 0;
    let initialScale = 1;
    let panStartX = 0;
    let panStartY = 0;
    let panStartTranslateX = 0;
    let panStartTranslateY = 0;
    let lastTapTime = 0;

    overlayEl.addEventListener("click", e => {
      if (e.target === overlayEl && currentScale <= 1) close();
    });

    function applyTransform(): void {
      image.style.transform = `scale(${currentScale}) translate(${translateX}px, ${translateY}px)`;
    }

    function resetTransform(): void {
      currentScale = 1;
      translateX = 0;
      translateY = 0;
      image.style.transform = "";
    }

    overlayEl.addEventListener(
      "touchstart",
      e => {
        const t = e.touches;
        if (t.length === 2) {
          initialDist = Math.hypot(
            t[1].clientX - t[0].clientX,
            t[1].clientY - t[0].clientY
          );
          initialScale = currentScale;
        } else if (t.length === 1) {
          const now = Date.now();
          if (now - lastTapTime < 300) {
            e.preventDefault();
            if (currentScale > 1) {
              resetTransform();
            } else {
              currentScale = 2;
              translateX = 0;
              translateY = 0;
              applyTransform();
            }
            lastTapTime = 0;
            panStartX = t[0].clientX;
            panStartY = t[0].clientY;
            panStartTranslateX = translateX;
            panStartTranslateY = translateY;
          } else {
            lastTapTime = now;
            if (currentScale > 1) {
              panStartX = t[0].clientX;
              panStartY = t[0].clientY;
              panStartTranslateX = translateX;
              panStartTranslateY = translateY;
            }
          }
        }
      },
      { passive: false }
    );

    overlayEl.addEventListener(
      "touchmove",
      e => {
        const t = e.touches;
        if (t.length === 2) {
          e.preventDefault();
          const dist = Math.hypot(
            t[1].clientX - t[0].clientX,
            t[1].clientY - t[0].clientY
          );
          currentScale = Math.min(
            4,
            Math.max(1, initialScale * (dist / initialDist))
          );
          applyTransform();
        } else if (t.length === 1) {
          if (currentScale > 1) {
            e.preventDefault();
            translateX =
              panStartTranslateX + (t[0].clientX - panStartX) / currentScale;
            translateY =
              panStartTranslateY + (t[0].clientY - panStartY) / currentScale;
            const maxX = Math.max(
              0,
              (image.clientWidth - overlayEl.clientWidth / currentScale) / 2
            );
            const maxY = Math.max(
              0,
              (image.clientHeight - overlayEl.clientHeight / currentScale) / 2
            );
            translateX = Math.min(maxX, Math.max(-maxX, translateX));
            translateY = Math.min(maxY, Math.max(-maxY, translateY));
            applyTransform();
          } else {
            e.preventDefault();
          }
        }
      },
      { passive: false }
    );

    overlayEl.addEventListener("touchend", e => {
      if (e.touches.length === 0 && currentScale <= 1.05) {
        resetTransform();
      }
    });

    overlayEl.addEventListener("touchcancel", e => {
      if (e.touches.length === 0 && currentScale <= 1.05) {
        resetTransform();
      }
    });

    document.body.appendChild(overlayEl);
    document.body.style.overflow = "hidden";
    document.addEventListener("keydown", onKeyDown);
    activeClose = close;

    requestAnimationFrame(() => overlayEl.classList.add("opacity-100"));
    closeButton.focus();
  }

  function close(): void {
    if (!overlay) return;
    const el = overlay;
    overlay = null;
    activeClose = null;

    document.removeEventListener("keydown", onKeyDown);
    document.body.style.overflow = "";
    lastFocused?.focus();
    lastFocused = null;

    if (prefersReducedMotion()) {
      el.remove();
      return;
    }
    const remove = () => el.remove();
    el.addEventListener("transitionend", remove, { once: true });
    window.setTimeout(remove, 250); // fallback in case transitionend never fires
    el.classList.remove("opacity-100");
  }

  function onKeyDown(e: KeyboardEvent): void {
    if (e.key === "Escape") {
      close();
    } else if (e.key === "Tab") {
      trapFocus(e);
    }
  }

  // Keep keyboard focus inside the open dialog.
  function trapFocus(e: KeyboardEvent): void {
    if (!overlay) return;
    const focusables = Array.from(
      overlay.querySelectorAll<HTMLElement>(
        'a[href], button, [tabindex]:not([tabindex="-1"])'
      )
    );
    if (focusables.length === 0) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }

  function triggerFromEvent(e: Event): HTMLImageElement | null {
    if (!(e.target instanceof Element)) return null;
    const image = e.target.closest("img");
    if (
      !(image instanceof HTMLImageElement) ||
      !article.contains(image) ||
      image.closest("a")
    ) {
      return null;
    }
    return image;
  }

  function activate(image: HTMLImageElement): void {
    open(image.currentSrc || image.src, image.alt, image);
  }

  article.addEventListener("click", e => {
    const image = triggerFromEvent(e);
    if (!image) return;
    e.preventDefault();
    activate(image);
  });

  article.addEventListener("keydown", e => {
    if (e.key !== "Enter" && e.key !== " " && e.key !== "Spacebar") return;
    const image = triggerFromEvent(e);
    if (!image) return;
    e.preventDefault();
    activate(image);
  });
}
