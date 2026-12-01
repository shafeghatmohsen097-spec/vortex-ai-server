import express from "express";
import cors from "cors";
import os from "node:os";
import path from "node:path";
import fs from "node:fs/promises";
import { randomUUID, timingSafeEqual } from "node:crypto";
import { bundle } from "@remotion/bundler";
import { selectComposition, renderMedia } from "@remotion/renderer";

const app = express();
app.use(cors({ origin: process.env.ALLOWED_ORIGIN || "*" }));
app.use(express.json({ limit: "256kb" }));
const PORT = process.env.PORT || 10000;
const API_KEY = process.env.RENDER_API_KEY || "";
let busy = false;

function authorized(req) {
  if (!API_KEY) return false;
  const supplied = String(req.headers.authorization || "").replace(/^Bearer\s+/i, "");
  const a = Buffer.from(supplied), b = Buffer.from(API_KEY);
  return a.length === b.length && timingSafeEqual(a, b);
}
app.get("/health", (_req, res) => res.json({
  success: true, service: "VORTEX Remotion Renderer",
  engine: "Remotion + React + FFmpeg",
  ready: true, busy, authConfigured: Boolean(API_KEY)
}));
app.post("/render", async (req, res) => {
  if (!authorized(req)) return res.status(401).json({ success:false, error:"Set RENDER_API_KEY on the server and send it as Bearer token." });
  if (busy) return res.status(429).json({ success:false, error:"Renderer is busy. Retry shortly." });
  const spec = req.body || {};
  const title = typeof spec.title === "string" ? spec.title.slice(0,100) : "Motion Graphics";
  const duration = Math.max(5, Math.min(30, Math.floor(Number(spec.durationSeconds) || 15)));
  const fps = 30, width = spec.aspectRatio === "9:16" ? 720 : 1280;
  const height = spec.aspectRatio === "9:16" ? 1280 : 720;
  const scenes = Array.isArray(spec.scenes) ? spec.scenes.slice(0,12) : [];
  if (!scenes.length) return res.status(400).json({success:false,error:"Provide at least one scene."});
  if (scenes.some(s => typeof s.text !== "string" || s.text.length > 180)) return res.status(400).json({success:false,error:"Each scene needs text (max 180 characters)."});
  busy = true;
  const job = randomUUID();
  const dir = path.join(os.tmpdir(), "vortex-render-" + job);
  try {
    await fs.mkdir(path.join(dir,"src"), {recursive:true});
    const entry = `import React from "react";
import {Composition, registerRoot, useCurrentFrame} from "remotion";
const scenes = ${JSON.stringify(scenes)};
const title = ${JSON.stringify(title)};
const duration = ${duration} * 30;
const colors = ["#7c3aed","#06b6d4","#f97316","#22c55e"];
const Video = () => {
 const frame = useCurrentFrame();
 const sceneIndex = Math.min(scenes.length-1, Math.floor(frame / (duration/scenes.length)));
 const local = (frame - sceneIndex*(duration/scenes.length)) / (duration/scenes.length);
 const scene = scenes[sceneIndex] || {};
 const color = scene.color || colors[sceneIndex%colors.length];
 const fade = Math.min(1, local*5, (1-local)*5);
 const drift = Math.sin(frame/18)*24;
 return <div style={{width:"100%",height:"100%",background:"radial-gradient(circle at 50% 42%, "+color+"55, #080914 65%)",display:"flex",alignItems:"center",justifyContent:"center",overflow:"hidden",fontFamily:"Arial,sans-serif",color:"white",position:"relative"}}>
  {Array.from({length:55},(_,i)=><div key={i} style={{position:"absolute",left:((i*137)%100)+"%",top:((i*71)%100)+"%",width:(i%4+2)+"px",height:(i%4+2)+"px",borderRadius:"50%",background:"#fff",opacity:.15+((i%5)/10),transform:"translateY("+((frame*(i%3+1)*.7)%120)+"px)"}}/> )}
  <div style={{position:"absolute",width:"65%",height:"65%",border:"2px solid "+color,borderRadius:scene.shape==="square"?"18%":"50%",boxShadow:"0 0 70px "+color,transform:"rotate("+(frame*.35)+"deg) scale("+(0.75+Math.sin(frame/15)*.08)+")",opacity:.65}}/>
  <div style={{zIndex:2,textAlign:"center",maxWidth:"82%",opacity:fade,transform:"translateY("+drift+"px)"}}>
   <div style={{fontSize:22,letterSpacing:8,textTransform:"uppercase",color:color,marginBottom:24}}>{title}</div>
   <div style={{fontSize:Math.round(width*.055),fontWeight:800,lineHeight:1.15,textShadow:"0 8px 40px #000"}}>{scene.text}</div>
   {scene.subtitle ? <div style={{fontSize:Math.round(width*.022),marginTop:28,opacity:.8}}>{scene.subtitle}</div> : null}
  </div>
  <div style={{position:"absolute",bottom:35,left:35,right:35,height:4,background:"#ffffff22"}}><div style={{height:"100%",width:(frame/duration*100)+"%",background:color}}/></div>
 </div>;
};
const Root = () => <Composition id="VortexVideo" component={Video} durationInFrames={duration} fps={30} width={${width}} height={${height}} />;
registerRoot(Root);
`;
    await fs.writeFile(path.join(dir,"src","index.jsx"), entry);
    const serveUrl = await bundle({ entryPoint:path.join(dir,"src","index.jsx"), webpackOverride:(config)=>config });
    const composition = await selectComposition({serveUrl,id:"VortexVideo"});
    const output = path.join(dir,"output.mp4");
    await renderMedia({composition,serveUrl,codec:"h264",outputLocation:output,crf:28,concurrency:1});
    const stat = await fs.stat(output);
    if (!stat.size) throw new Error("Render output is empty");
    res.setHeader("Content-Type","video/mp4");
    res.setHeader("Content-Disposition",'attachment; filename="vortex-motion-graphics.mp4"');
    res.setHeader("X-Render-Duration",String(duration));
    res.send(await fs.readFile(output));
  } catch (e) {
    console.error("Remotion render failed:",e?.stack || e);
    if (!res.headersSent) res.status(500).json({success:false,error:"Remotion render failed",details:String(e?.message || e).slice(0,500)});
  } finally {
    busy = false;
    await fs.rm(dir,{recursive:true,force:true}).catch(()=>{});
  }
});
app.listen(PORT,()=>console.log("VORTEX Remotion renderer listening on "+PORT));
