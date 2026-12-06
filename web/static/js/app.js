// Small progressive enhancements (no inline scripts: CSP).
document.querySelectorAll("[data-attach-select]").forEach(sel => {
  const form = sel.closest("form");
  const sync = () => { form.action = sel.value; };
  sel.addEventListener("change", sync); sync();
});
