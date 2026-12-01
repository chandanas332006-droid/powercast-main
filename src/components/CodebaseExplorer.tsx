import React, { useEffect, useState } from 'react';
import { Check, Copy, FileCode2, FolderTree, Terminal } from 'lucide-react';
import type { PowerCastFileEntry } from '../types/powercast';

const WINDOWS_RUNBOOK = [
  { step: '1. Setup venv & packages', cmd: 'cd PowerCast && python -m venv .venv && .venv\\Scripts\\activate && pip install -r requirements.txt' },
  { step: '2. Inspect 670 CSV files (D: drive)', cmd: 'python -m scripts.check_dataset --dataset-dir D:\\PowerCast\\dataset' },
  { step: '3. Stream-process to Parquet (resumable)', cmd: 'python -m scripts.process_data --dataset-dir D:\\PowerCast\\dataset' },
  { step: '4. Validate trace & 5-min coverage', cmd: 'python -m scripts.data_validation' },
  { step: '5. Aggregate 5-min sweep-line series', cmd: 'python -m scripts.aggregate_data' },
  { step: '6. Train Baseline, GRU & Transformer', cmd: 'python -m scripts.train_baseline && python -m scripts.train_gru && python -m scripts.train_transformer' },
  { step: '7. Evaluate & select best model', cmd: 'python -m scripts.evaluate' },
  { step: '8. Launch Streamlit + Plotly UI', cmd: 'streamlit run app.py' },
];

export const CodebaseExplorer: React.FC = () => {
  const [files, setFiles] = useState<PowerCastFileEntry[]>([]);
  const [selectedPath, setSelectedPath] = useState<string>('app.py');
  const [fileContent, setFileContent] = useState<string>('');
  const [loadingFile, setLoadingFile] = useState<boolean>(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  useEffect(() => {
    fetch('/api/powercast/files')
      .then((r) => r.json())
      .then((data) => {
        const list: PowerCastFileEntry[] = data.files || [];
        setFiles(list);
        if (list.length > 0 && !list.some((f) => f.path === selectedPath)) {
          setSelectedPath(list[0].path);
        }
      })
      .catch(() => setFiles([]));
  }, []);

  useEffect(() => {
    if (!selectedPath) return;
    setLoadingFile(true);
    fetch(`/api/powercast/file?path=${encodeURIComponent(selectedPath)}`)
      .then((r) => r.json())
      .then((data) => setFileContent(data.content || ''))
      .catch(() => setFileContent('Unable to load file content.'))
      .finally(() => setLoadingFile(false));
  }, [selectedPath]);

  const copyText = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 1600);
    } catch {
      // Clipboard blocked in non-HTTPS contexts
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex items-center justify-between gap-4 mb-4">
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4 text-blue-600" />
            <h2 className="text-base font-semibold text-slate-900">
              Windows 16 GB RAM Pipeline Runbook (D: Drive Dataset)
            </h2>
          </div>
          <span className="text-xs text-slate-500">Polars Streaming · PyTorch · Streamlit · Gemini</span>
        </div>

        <div className="divide-y divide-slate-100 border border-slate-200 rounded-md">
          {WINDOWS_RUNBOOK.map((item) => (
            <div
              key={item.step}
              className="flex flex-col md:flex-row md:items-center justify-between gap-3 px-3.5 py-2.5 text-xs"
            >
              <span className="font-medium text-slate-700 shrink-0 w-64">{item.step}</span>
              <code className="font-mono text-slate-900 bg-slate-50 px-2.5 py-1 rounded border border-slate-200 flex-1 overflow-x-auto whitespace-nowrap">
                {item.cmd}
              </code>
              <button
                type="button"
                onClick={() => copyText(item.step, item.cmd)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded hover:bg-slate-50 transition-colors shrink-0 whitespace-nowrap"
              >
                {copiedKey === item.step ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedKey === item.step ? 'Copied' : 'Copy'}
              </button>
            </div>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-4">
          <div className="flex items-center gap-2 pb-3 mb-3 border-b border-slate-100">
            <FolderTree className="w-4 h-4 text-slate-600" />
            <h3 className="text-sm font-semibold text-slate-900">PowerCast/ Project Files ({files.length})</h3>
          </div>
          <div className="space-y-1 max-h-[540px] overflow-y-auto pr-1">
            {files.map((f) => {
              const active = f.path === selectedPath;
              return (
                <button
                  key={f.path}
                  type="button"
                  onClick={() => setSelectedPath(f.path)}
                  className={`w-full flex items-center justify-between gap-2 px-3 py-2 text-left text-xs rounded-md transition-colors ${
                    active
                      ? 'bg-blue-50 text-blue-700 font-medium'
                      : 'text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  <span className="truncate font-mono">{f.path}</span>
                  <span className="text-[11px] text-slate-400 font-mono tabular-nums shrink-0">
                    {(f.sizeBytes / 1024).toFixed(1)} KB
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-8 bg-white border border-slate-200 rounded-lg flex flex-col">
          <div className="flex items-center justify-between gap-4 px-4 py-3 border-b border-slate-200">
            <div className="flex items-center gap-2 min-w-0">
              <FileCode2 className="w-4 h-4 text-blue-600 shrink-0" />
              <span className="font-mono text-xs font-medium text-slate-900 truncate">
                PowerCast/{selectedPath}
              </span>
            </div>
            <button
              type="button"
              onClick={() => copyText('code', fileContent)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              {copiedKey === 'code' ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
              {copiedKey === 'code' ? 'Copied' : 'Copy File'}
            </button>
          </div>
          <pre className="p-4 text-xs font-mono text-slate-800 bg-slate-50/70 overflow-auto max-h-[540px] leading-relaxed flex-1">
            {loadingFile ? 'Loading source file...' : fileContent}
          </pre>
        </div>
      </div>
    </div>
  );
};
