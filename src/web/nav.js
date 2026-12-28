const NAV_LINKS = [
  { label: "Chat",          href: "/" },
  { label: "Control Panel", href: "/control-panel/" },
  { label: "Training",      href: "/training/" },
  { label: "Tokenizer",     href: "/tokenizer/" },
  { label: "Playroom",      href: "/playroom/" },
  { label: "Memory Search", href: "/memory-search/" },
];

export function insertNav() {
  const nav = document.createElement("nav");
  nav.className = "site-nav";

  const title = document.createElement("span");
  title.className = "nav-title";
  title.textContent = "Scout";
  nav.appendChild(title);


  for (const { label, href } of NAV_LINKS) {
    const a = document.createElement("a");
    a.href = href;
    a.textContent = label;

    const isHome = href === "/" && window.location.pathname === "/";
    const isActive = isHome || (href !== "/" && `${window.location.pathname}/`.startsWith(href));
    if (isActive) {
      a.classList.add("active");
      a.setAttribute("aria-current", "page");
    }

    nav.appendChild(a);
  }

  document.body.insertBefore(nav, document.body.firstChild);
}
