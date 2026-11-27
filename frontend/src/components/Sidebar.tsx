"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV = [
  { href: "/", icon: "◈", title: "My learning" },
  { href: "/path", icon: "◇", title: "Learning path" },
  { href: "/catalog", icon: "▦", title: "Course catalog" },
  { href: "/admin", icon: "◫", title: "Admin analytics" },
];

export default function Sidebar() {
  const pathname = usePathname();
  return (
    <aside className="sidebar">
      <Link href="/" className="brand"><span className="brand-mark">✳</span><span>Skill<span className="brand-accent">Trellis</span><small>LEARNING PLATFORM</small></span></Link>
      <div className="sidebar-section-label">WORKSPACE</div>
      <nav aria-label="Primary navigation" className="main-nav">
        {NAV.map((item) => (
          <Link key={item.href} href={item.href} className={`nav-item ${pathname === item.href ? "active" : ""}`}>
            <span aria-hidden="true" className="nav-icon">{item.icon}</span>{item.title}
          </Link>
        ))}
      </nav>
      <div className="sidebar-bottom">
        <div className="sidebar-note"><span className="note-icon">◉</span><strong>ML-first learning</strong><p>Grounded recommendations. Transparent prerequisites. Clear progress.</p></div>
        <div className="demo-tag">● SYNTHETIC DEMO DATA</div>
      </div>
    </aside>
  );
}
