"use client";

import { useState } from "react";
import { UploadCloud, CheckCircle2, AlertTriangle, Clock, Activity } from "lucide-react";
import Image from "next/image";

type InferenceResponse = {
  prediction: string;
  score: number;
  inference_time: number;
  heatmap_base64: string;
  original_base64: string;
};

export default function SingleInspectPage() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<InferenceResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleFileDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    handleFiles(e.dataTransfer.files);
  };

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) handleFiles(e.target.files);
  };

  const handleFiles = (files: FileList) => {
    const selected = files[0];
    if (selected && selected.type.startsWith("image/")) {
      setFile(selected);
      setPreview(URL.createObjectURL(selected));
      setResult(null);
      setError(null);
    }
  };

  const runDetection = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        throw new Error(await res.text());
      }

      const data: InferenceResponse = await res.json();
      setResult(data);
    } catch (err: any) {
      setError(err.message || "Failed to reach inference API.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="w-full mx-auto animate-in fade-in duration-500 pb-12 pt-4">
      <div className="mb-10 text-center flex flex-col items-center justify-center space-y-3">
        <h2 className="text-xl font-bold flex items-center gap-2 text-blue-500 tracking-wide">
          <Activity className="h-6 w-6" />
          VisionGuard
        </h2>
        <h1 className="text-4xl font-extrabold tracking-tight text-white mb-2">Live Inspection Pipeline</h1>
        <p className="text-zinc-400 max-w-2xl">Upload an industrial surface capture to execute the nearest-neighbor anomaly extrapolation via our high-speed PyTorch Gateway.</p>
      </div>

      {!result && (
        <div className="space-y-6 max-w-4xl mx-auto">
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleFileDrop}
            className="border-2 border-dashed border-zinc-700 bg-zinc-900/50 hover:bg-zinc-800/50 transition-colors rounded-2xl p-16 text-center cursor-pointer group"
          >
            <input
              type="file"
              id="fileInput"
              accept="image/*"
              className="hidden"
              onChange={handleFileInput}
            />
            <label htmlFor="fileInput" className="cursor-pointer flex flex-col items-center w-full">
              {preview ? (
                 <div className="relative w-full max-w-md aspect-video rounded-xl overflow-hidden shadow-2xl border border-zinc-700">
                   <Image src={preview} alt="Upload preview" fill className="object-cover" />
                 </div>
              ) : (
                <>
                   <div className="w-20 h-20 rounded-full bg-blue-500/10 flex items-center justify-center mb-6 group-hover:scale-110 transition-transform">
                     <UploadCloud className="h-10 w-10 text-blue-500" />
                   </div>
                   <h3 className="text-2xl font-semibold text-zinc-200 mb-3">Drop Component Image Here</h3>
                   <p className="text-zinc-500 text-base">Supports PNG, JPG, JPEG</p>
                </>
              )}
            </label>
          </div>

          <div className="flex justify-center gap-4 items-center mt-8">
            <button
              onClick={runDetection}
              disabled={!file || loading}
              className={`px-10 py-4 text-lg rounded-xl font-bold shadow-lg transition-all ${
                !file || loading
                  ? "bg-zinc-800 text-zinc-500 cursor-not-allowed"
                  : "bg-blue-600 hover:bg-blue-500 text-white hover:-translate-y-1 hover:shadow-blue-500/25"
              }`}
            >
              {loading ? "CALCULATING RESNET FEATURES..." : "EXECUTE INFERENCE CYCLE"}
            </button>
          </div>
          
          {error && (
            <div className="p-4 rounded-lg bg-red-500/10 border border-red-500/20 text-red-500 flex items-center justify-center gap-3 mt-4">
              <AlertTriangle className="h-5 w-5" />
              {error}
            </div>
          )}
        </div>
      )}

      {/* INFERENCE RESULTS DASHBOARD */}
      {result && (
        <div className="space-y-8 animate-in slide-in-from-bottom flex flex-col w-full duration-700 mt-12">
           <div className="flex items-center justify-between border-b border-zinc-800 pb-4">
             <h2 className="text-2xl font-bold text-white flex items-center gap-3">
               <Activity className="h-6 w-6 text-blue-500" />
               Inference Telemetry
             </h2>
             <button onClick={() => {setResult(null); setFile(null); setPreview(null);}} className="px-4 py-2 bg-zinc-800 hover:bg-zinc-700 text-white rounded-md text-sm font-medium transition-colors">
               + New Inspection
             </button>
           </div>
           
           <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
              {/* RAW IMAGE */}
              <div className="glass-panel rounded-xl overflow-hidden flex flex-col shadow-2xl">
                <div className="bg-zinc-900/90 p-4 text-center border-b border-zinc-800">
                   <span className="text-xs font-bold text-zinc-400 uppercase tracking-widest">RAW CAMERA FEED</span>
                </div>
                <div className="relative aspect-square w-full">
                  <Image src={`data:image/jpeg;base64,${result.original_base64}`} fill alt="Original" className="object-cover" />
                </div>
              </div>

              {/* HEATMAP */}
              <div className="glass-panel rounded-xl overflow-hidden flex flex-col shadow-2xl">
                <div className="bg-zinc-900/90 p-4 text-center border-b border-zinc-800">
                   <span className="text-xs font-bold text-zinc-400 uppercase tracking-widest">ANOMALY HEATMAP OVERLAY</span>
                </div>
                <div className="relative aspect-square w-full">
                  <Image src={`data:image/jpeg;base64,${result.heatmap_base64}`} fill alt="Heatmap" className="object-cover" />
                </div>
              </div>
              
              {/* DIAGNOSTIC */}
              <div className="glass-panel rounded-xl p-8 flex flex-col shadow-2xl">
                 <h3 className="text-sm font-bold text-zinc-500 uppercase tracking-widest mb-8 text-center">DIAGNOSTIC SNAPSHOT</h3>
                 
                 <div className="flex-1 flex flex-col items-center justify-center space-y-10">
                    {result.prediction === "anomaly" ? (
                      <div className="badge-fail flex items-center gap-3 glow-danger text-xl px-8 py-4">
                         <AlertTriangle className="h-6 w-6" />
                         CRITICAL: DEFECT DETECTED
                      </div>
                    ) : (
                      <div className="badge-pass flex items-center gap-3 glow-success text-xl px-8 py-4">
                         <CheckCircle2 className="h-6 w-6" />
                         PASS: SURFACE OPTIMAL
                      </div>
                    )}
                    
                    <div className="w-full space-y-3">
                      <div className="flex justify-between text-base">
                        <span className="text-zinc-400 uppercase tracking-wider text-sm font-bold">Latent Distance Score</span>
                        <span className="font-extrabold text-blue-400 text-xl">{result.score.toFixed(3)}</span>
                      </div>
                      <div className="w-full bg-zinc-800 h-3 rounded-full overflow-hidden">
                        <div 
                          className={`h-full ${result.prediction === "anomaly" ? "bg-red-500 glow-danger" : "bg-blue-500 glow-primary"}`} 
                          style={{ width: `${Math.min((result.score / 25) * 100, 100)}%` }} 
                        />
                      </div>
                    </div>
                    
                    <div className="w-full flex items-center justify-between p-5 rounded-xl bg-zinc-900/80 border border-zinc-800">
                       <span className="text-sm font-bold text-zinc-400 flex items-center gap-2 uppercase tracking-wide">
                         <Clock className="w-4 h-4" /> Compute Time
                       </span>
                       <span className="font-mono text-zinc-200 text-lg">{result.inference_time.toFixed(3)} s</span>
                    </div>
                 </div>
              </div>
           </div>
        </div>
      )}
    </div>
  );
}
