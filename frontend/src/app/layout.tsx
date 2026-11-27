import type {Metadata} from 'next';
import type {ReactNode} from 'react';
import ProductShell from '@/components/ProductShell';
import './globals.css';
import './product.css';
export const metadata:Metadata={title:'SkillTrellis | Professional learning',description:'Personalized professional learning and course discovery. Local product demonstration.'};
export default function RootLayout({children}:{children:ReactNode}){return <html lang="en"><body><ProductShell>{children}</ProductShell></body></html>}
