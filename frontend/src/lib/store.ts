import { request, type Course, type Recommendation } from './api';
export type StoreCourse = Course & {price_cents:number;owned:boolean;completed:boolean;missing:{skill:string;current:number|null;required:number;assessed:boolean}[]};
export type Order = {id:number;learner_id:string;learner_name:string;course_id:string;title:string;amount_cents:number;currency:string;source:string;occurred_at:string;status:string};
export type OwnerData = {career_goals:Record<string,number>;skill_gaps:Record<string,number>;unassessed_skills:Record<string,number>;revenue_cents:number;sales_count:number;learner_count:number;catalog_count:number;purchasing_learners:number;completed_purchases:number;completion_rate:number|null;delivered_pairs:number;attributed_purchases:number;attributed_rate:number|null;helpful:number;not_interested:number;monthly:{month:string;revenue_cents:number}[];courses:{id:string;title:string;difficulty:string;price_cents:number;sales:number;revenue_cents:number;completions:number}[];learners:{id:string;name:string;goal:string;assessed_skills:number;completed:number;purchases:number;spent_cents:number}[];transactions:Order[]};
export type Source='catalog'|'recommendation'|'path';
const post=(body:unknown):RequestInit=>({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
const base=(id:string)=>`/store/${encodeURIComponent(id)}`;
export const store={catalog:(id:string)=>request<StoreCourse[]>(base(id)+'/catalog'),
 recommendations:(id:string)=>request<{recommendations:Recommendation[]}>(base(id)+'/recommendations',{method:'POST'}),
 purchases:(id:string)=>request<Order[]>(base(id)+'/purchases'),
 checkout:(id:string,course_id:string,source:Source)=>request<{purchase_id:number;amount_cents:number;already_owned:boolean}>(base(id)+'/checkout',post({course_id,source})),
 complete:(id:string,course_id:string)=>request<{completed:string[]}>(base(id)+'/complete',post({course_id})),
 owner:()=>request<OwnerData>('/store/owner/analytics')};
export const money=(cents:number)=>new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',maximumFractionDigits:2}).format(cents/100);
export const pretty=(s:string)=>s.split(' ').map(x=>['sql','aws','llm','mlops','api'].includes(x.toLowerCase())?x.toUpperCase():x.charAt(0).toUpperCase()+x.slice(1)).join(' ');
export const percent=(n:number|null)=>n===null?'—':`${(n*100).toFixed(1)}%`;
