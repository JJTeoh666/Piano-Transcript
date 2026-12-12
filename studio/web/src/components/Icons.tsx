import type { SVGProps } from 'react';

type Props = SVGProps<SVGSVGElement> & { size?: number };

function Icon({ size = 18, children, ...rest }: Props) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...rest}>
      {children}
    </svg>
  );
}

export const Play = (p: Props) => <Icon {...p}><path d="M7 4.5v15l12.5-7.5z" fill="currentColor" stroke="none" /></Icon>;
export const Pause = (p: Props) => <Icon {...p}><rect x="6" y="4.5" width="4" height="15" rx="1.2" fill="currentColor" stroke="none" /><rect x="14" y="4.5" width="4" height="15" rx="1.2" fill="currentColor" stroke="none" /></Icon>;
export const Back = (p: Props) => <Icon {...p}><path d="M11 6l-6 6 6 6M19 6l-6 6 6 6" /></Icon>;
export const Forward = (p: Props) => <Icon {...p}><path d="M13 6l6 6-6 6M5 6l6 6-6 6" /></Icon>;
export const Open = (p: Props) => <Icon {...p}><path d="M3.5 7.5A2 2 0 0 1 5.5 5.5h4l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z" /></Icon>;
export const Download = (p: Props) => <Icon {...p}><path d="M12 4v11M7 10.5l5 5 5-5M5 19.5h14" /></Icon>;
export const Sliders = (p: Props) => <Icon {...p}><path d="M4 7h9M17 7h3M4 17h3M11 17h9" /><circle cx="15" cy="7" r="2" /><circle cx="9" cy="17" r="2" /></Icon>;
export const Sun = (p: Props) => <Icon {...p}><circle cx="12" cy="12" r="4" /><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4" /></Icon>;
export const Moon = (p: Props) => <Icon {...p}><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" /></Icon>;
export const Close = (p: Props) => <Icon {...p}><path d="M6 6l12 12M18 6L6 18" /></Icon>;
export const Sparkle = (p: Props) => <Icon {...p}><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z" /><path d="M19 16l.7 1.8 1.8.7-1.8.7L19 21l-.7-1.8-1.8-.7 1.8-.7z" /></Icon>;
export const Compare = (p: Props) => <Icon {...p}><path d="M7 4v16M17 4v16M4 8h6M14 16h6" /></Icon>;
export const Score = (p: Props) => <Icon {...p}><path d="M3 7h18M3 10.5h18M3 14h18M3 17.5h18" opacity=".55" /><path d="M9 17V8.5l7-2v9" /><circle cx="7.5" cy="17" r="1.8" fill="currentColor" /><circle cx="14.5" cy="15.5" r="1.8" fill="currentColor" /></Icon>;
export const Roll = (p: Props) => <Icon {...p}><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M7 8h5M10 12h7M6 16h4" strokeWidth={2.4} /></Icon>;
export const List = (p: Props) => <Icon {...p}><path d="M9 6.5h11M9 12h11M9 17.5h11" /><circle cx="4.5" cy="6.5" r="1" fill="currentColor" /><circle cx="4.5" cy="12" r="1" fill="currentColor" /><circle cx="4.5" cy="17.5" r="1" fill="currentColor" /></Icon>;
export const Chords = (p: Props) => <Icon {...p}><rect x="3.5" y="5" width="7" height="14" rx="1.5" /><rect x="13.5" y="5" width="7" height="14" rx="1.5" /></Icon>;
export const Panel = (p: Props) => <Icon {...p}><rect x="3.5" y="4.5" width="17" height="15" rx="2" /><path d="M15 4.5v15" /></Icon>;
export const Volume = (p: Props) => <Icon {...p}><path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z" /><path d="M15.5 9a4 4 0 0 1 0 6M18 6.5a7.5 7.5 0 0 1 0 11" /></Icon>;
export const Chevron = (p: Props) => <Icon {...p}><path d="M6 9l6 6 6-6" /></Icon>;
export const Plus = (p: Props) => <Icon {...p}><path d="M12 5v14M5 12h14" /></Icon>;
export const Minus = (p: Props) => <Icon {...p}><path d="M5 12h14" /></Icon>;
export const Fit = (p: Props) => <Icon {...p}><path d="M4 9V5h4M20 9V5h-4M4 15v4h4M20 15v4h-4" /></Icon>;
export const Wand = (p: Props) => <Icon {...p}><path d="M4 20L15 9M14 4v3M19 9h-3M17.5 5.5l-2 2M10 4.5l.6 1.4L12 6.5l-1.4.6L10 8.5l-.6-1.4L8 6.5l1.4-.6z" /></Icon>;
export const External = (p: Props) => <Icon {...p}><path d="M14 4h6v6M20 4l-9 9M18 14v4.5a1.5 1.5 0 0 1-1.5 1.5h-11A1.5 1.5 0 0 1 4 18.5v-11A1.5 1.5 0 0 1 5.5 6H10" /></Icon>;
export const Folder = Open;
export const Wave = (p: Props) => <Icon {...p}><path d="M3 12h2l2-5 3 10 3-14 3 12 2-6 1.5 3H21" /></Icon>;
export const Piano = (p: Props) => <Icon {...p}><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M8 4v16M12.5 4v16M17 4v16" opacity=".5" /><rect x="6.5" y="4" width="3" height="9" rx=".6" fill="currentColor" /><rect x="15.5" y="4" width="3" height="9" rx=".6" fill="currentColor" /></Icon>;
export const File = (p: Props) => <Icon {...p}><path d="M14 3.5H7a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8.5z" /><path d="M14 3.5v5h5" /></Icon>;
export const Check = (p: Props) => <Icon {...p}><path d="M5 12.5l4.5 4.5L19 7.5" /></Icon>;
export const Info = (p: Props) => <Icon {...p}><circle cx="12" cy="12" r="8.5" /><path d="M12 11v5M12 8h.01" /></Icon>;
export const Chart = (p: Props) => <Icon {...p}><path d="M4 19.5h16" /><path d="M5 15l4.5-5 3.5 3 6-7" /><circle cx="9.5" cy="10" r="1.1" fill="currentColor" /><circle cx="13" cy="13" r="1.1" fill="currentColor" /></Icon>;
export const Bars = (p: Props) => <Icon {...p}><path d="M4 19.5h16" /><rect x="5.5" y="11" width="3" height="6.5" rx=".8" /><rect x="10.5" y="6" width="3" height="11.5" rx=".8" /><rect x="15.5" y="9" width="3" height="8.5" rx=".8" /></Icon>;
export const Layers = (p: Props) => <Icon {...p}><path d="M12 4l8.5 4.5L12 13 3.5 8.5z" /><path d="M3.5 12.5L12 17l8.5-4.5" /><path d="M3.5 16.5L12 21l8.5-4.5" opacity=".6" /></Icon>;
export const Code = (p: Props) => <Icon {...p}><path d="M8.5 7L3.5 12l5 5M15.5 7l5 5-5 5M13.5 4.5l-3 15" /></Icon>;
