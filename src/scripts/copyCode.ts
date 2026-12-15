const COPY_LABEL = "Copy";

export function attachCopyButtons(root: ParentNode = document): void {
  // Mermaid diagrams live in <pre class="mermaid">. Skip them so the button
  // text does not become part of the diagram source.
  const codeBlocks = Array.from(
    root.querySelectorAll<HTMLPreElement>("pre:not(.mermaid)")
  );

  for (const codeBlock of codeBlocks) {
    if (codeBlock.closest("[data-code-wrapper]")) continue;

    const wrapper = document.createElement("div");
    wrapper.dataset.codeWrapper = "true";
    wrapper.style.position = "relative";

    const computedStyle = getComputedStyle(codeBlock);
    const hasFileNameOffset =
      computedStyle.getPropertyValue("--file-name-offset").trim() !== "";

    const topClass = hasFileNameOffset ? "top-(--file-name-offset)" : "-top-3";

    const copyButton = document.createElement("button");
    copyButton.type = "button";
    copyButton.className = `copy-code border-border bg-muted text-foreground hover:border-accent hover:text-accent absolute end-3 ${topClass} cursor-pointer rounded border px-2 py-1 text-xs leading-4 font-medium transition-colors`;
    copyButton.textContent = COPY_LABEL;
    codeBlock.setAttribute("tabindex", "0");
    codeBlock.appendChild(copyButton);

    codeBlock.parentNode?.insertBefore(wrapper, codeBlock);
    wrapper.appendChild(codeBlock);

    copyButton.addEventListener("click", async () => {
      const code = codeBlock.querySelector("code");
      const text = code?.innerText ?? "";

      try {
        await navigator.clipboard.writeText(text);
      } catch {
        // Clipboard access may be denied; leave the button unchanged.
        return;
      }

      copyButton.textContent = "Copied";
      window.setTimeout(() => {
        copyButton.textContent = COPY_LABEL;
      }, 1200);
    });
  }
}
