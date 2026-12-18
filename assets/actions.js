export default function({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector(".nc");
  root.innerHTML = data;
  const menu = root.querySelector("nav");
  const toggle = root.querySelector(".toggle");
  function openMenu(open) {
    menu?.classList.toggle("open", open);
    toggle?.setAttribute("aria-expanded", String(open));
  }
  function close(e) {
    if (e.key === "Escape" || (e.type === "click" && !root.contains(e.target))) openMenu(false);
  }
  if (menu) {
    document.addEventListener("click", close);
    document.addEventListener("keydown", close);
  }
  root.onclick = event => {
    const btn = event.target.closest("button");
    if (!btn) return;
    if (btn === toggle) return openMenu(!menu.classList.contains("open"));
    openMenu(false);
    if (btn.dataset.slide) {
      const frames = [...root.querySelectorAll(".portrait")];
      const index = (frames.findIndex(f=>f.dataset.pos==="0") + Number(btn.dataset.slide) + frames.length) % frames.length;
      frames.forEach((f,i)=>f.dataset.pos=(i-index+frames.length)%frames.length);
      root.querySelector(".current").textContent = frames[index].dataset.label;
      root.querySelectorAll(".dots span").forEach((d,i)=>d.classList.toggle("lit",i===index));
    }
    if (btn.dataset.detail) {
      const dialog = root.querySelector("dialog");
      dialog.querySelector("img").src = btn.querySelector("img").src;
      dialog.querySelector("img").alt = btn.dataset.detail;
      dialog.querySelector("h3").textContent = btn.dataset.detail;
      dialog.querySelector("small").textContent = btn.dataset.extra;
      dialog.querySelector(".cta").dataset.action = "use:"+btn.dataset.id;
      dialog.showModal();
    }
    if (btn.classList.contains("close")) btn.closest("dialog").close();
    if (btn.dataset.action) {
      btn.closest("dialog")?.close();
      if (!btn.dataset.action.startsWith("sample:")) {
        document.querySelector('[data-testid="stMain"]')?.scrollTo({top:0, behavior:"instant"});
      }
      setTriggerValue("action",btn.dataset.action);
    }
  };
  return () => {
    document.removeEventListener("click", close);
    document.removeEventListener("keydown", close);
  };
}