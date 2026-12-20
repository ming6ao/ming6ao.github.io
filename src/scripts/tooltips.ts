let popup: HTMLDivElement | null = null;
let activeTrigger: HTMLElement | null = null;
let globalListenersAttached = false;

function ensurePopup(): HTMLDivElement {
  if (popup && popup.isConnected) return popup;

  popup = document.createElement("div");
  popup.id = "term-tooltip";
  popup.className = "term-tooltip-popup";
  popup.setAttribute("role", "tooltip");
  document.body.appendChild(popup);
  return popup;
}

function positionPopup(trigger: HTMLElement, element: HTMLElement): void {
  const rect = trigger.getBoundingClientRect();
  const popupRect = element.getBoundingClientRect();
  const margin = 8;
  const gap = 8;

  let left = rect.left + rect.width / 2 - popupRect.width / 2;
  left = Math.min(
    Math.max(left, margin),
    window.innerWidth - popupRect.width - margin
  );

  let top = rect.top - popupRect.height - gap;
  if (top < margin) top = rect.bottom + gap;

  element.style.left = `${Math.round(left)}px`;
  element.style.top = `${Math.round(top)}px`;
}

function showTooltip(trigger: HTMLElement): void {
  const definition = trigger.dataset.tooltip;
  if (!definition) return;

  const element = ensurePopup();
  activeTrigger = trigger;
  element.textContent = definition;
  element.classList.add("is-visible");
  positionPopup(trigger, element);
}

function hideTooltip(trigger?: HTMLElement): void {
  if (trigger && activeTrigger !== trigger) return;
  activeTrigger = null;
  popup?.classList.remove("is-visible");
}

function attachGlobalListeners(): void {
  if (globalListenersAttached) return;
  globalListenersAttached = true;

  document.addEventListener("keydown", event => {
    if (event.key === "Escape") hideTooltip();
  });

  document.addEventListener("pointerdown", event => {
    if (!activeTrigger) return;
    const target = event.target;
    if (
      target instanceof Node &&
      (activeTrigger.contains(target) || popup?.contains(target))
    ) {
      return;
    }
    hideTooltip();
  });

  const reposition = () => {
    if (activeTrigger && popup) positionPopup(activeTrigger, popup);
  };
  window.addEventListener("scroll", reposition, true);
  window.addEventListener("resize", reposition);
}

export function initTooltips(article: HTMLElement): void {
  hideTooltip();
  attachGlobalListeners();

  const terms = article.querySelectorAll<HTMLElement>("abbr[title]");
  for (const term of terms) {
    if (term.dataset.tooltipReady === "true") continue;

    const definition = term.getAttribute("title")?.trim();
    if (!definition) continue;

    const label = term.textContent?.trim();

    term.dataset.tooltip = definition;
    term.dataset.tooltipReady = "true";
    term.removeAttribute("title");
    term.classList.add("term-tooltip");
    term.tabIndex = 0;
    term.setAttribute(
      "aria-label",
      label ? `${label}: ${definition}` : definition
    );

    term.addEventListener("pointerenter", event => {
      if (event.pointerType === "mouse") showTooltip(term);
    });
    term.addEventListener("pointerleave", event => {
      if (event.pointerType === "mouse") hideTooltip(term);
    });
    term.addEventListener("focus", () => showTooltip(term));
    term.addEventListener("blur", () => hideTooltip(term));
    term.addEventListener("click", event => {
      if (window.matchMedia("(hover: hover)").matches) return;
      event.preventDefault();
      showTooltip(term);
    });
  }
}
