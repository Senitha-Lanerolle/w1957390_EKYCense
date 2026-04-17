import React from 'react';
import { cn } from '@/lib/utils';
import { 
  Info, 
  ShieldCheck, 
  AlertTriangle, 
  Zap, 
  ChevronDown, 
  ExternalLink,
  ChevronRight,
  ClipboardList
} from 'lucide-react';

interface Explanation {
  summary: string;
  decision_layers: {
    model_assessment: string;
    policy_decision: string;
    final_outcome: string;
  };
  uncertainty_type: string;
  drivers: Array<{ label: string; description: string }>;
  risks: Array<{ label: string; description: string }>;
  recommended_action: string;
  ranking_reason?: {
    summary: string;
    data_points: string[];
    feature_basis: string[];
  };
  metadata?: {
    schema_version: string;
    generated_at: string;
  };
  explanation_legacy?: string;
}

interface ExplanationPanelProps {
  explanation: Explanation | string;
  className?: string;
}

export function ExplanationPanel({ explanation, className }: ExplanationPanelProps) {
  // Support legacy string fallback
  if (typeof explanation === 'string') {
    return (
      <div className={cn("bg-blue-50/50 border border-blue-100 rounded-xl p-4", className)}>
        <p className="text-sm text-blue-900 leading-relaxed font-medium">{explanation}</p>
        <div className="mt-2 text-[10px] text-blue-400 font-mono">Legacy explanation format</div>
      </div>
    );
  }

  const {
    summary = "No detailed explanation available for this forensic audit.",
    decision_layers = { model_assessment: "UNKNOWN", policy_decision: "UNKNOWN", final_outcome: "UNKNOWN" },
    uncertainty_type = "NONE",
    drivers = [],
    risks = [],
    recommended_action = "Manual review required.",
    ranking_reason,
    metadata
  } = (typeof explanation === 'object' ? explanation : {}) as any;

  const isHighRisk = decision_layers?.final_outcome === 'MATCH' || uncertainty_type !== 'NONE';

  return (
    <div className={cn("flex flex-col gap-6", className)}>
      {/* LEVEL 1: Summary Narrative */}
      <div className="bg-white border-b border-border/50 pb-6">
        <div className="flex items-start gap-4">
          <div className={cn(
            "p-2.5 rounded-xl",
            isHighRisk ? "bg-amber-50 text-amber-600" : "bg-emerald-50 text-emerald-600"
          )}>
            {isHighRisk ? <AlertTriangle className="h-5 w-5" /> : <ShieldCheck className="h-5 w-5" />}
          </div>
          <div className="flex-1">
            <h2 className="text-base font-semibold text-foreground mb-1">Result Narrative</h2>
            <p className="text-sm text-muted-foreground leading-relaxed">
              {summary}
            </p>
          </div>
        </div>
      </div>

      {/* LEVEL 2: Evidence Layer (Drivers & Risks) */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Drivers */}
        <div className="space-y-3">
          <h3 className="text-[11px] font-bold text-muted-foreground uppercase tracking-widest flex items-center gap-1.5">
            <Zap className="h-3 w-3 text-emerald-500 fill-emerald-500" />
            Decision Drivers
          </h3>
          <div className="flex flex-col gap-2">
            {drivers.length > 0 ? drivers.map((d, i) => (
              <div key={i} className="bg-muted/40 rounded-lg p-3 border border-border/40 transition-colors hover:bg-muted/60">
                <p className="text-xs font-semibold text-foreground mb-0.5">{d.label}</p>
                <p className="text-[11px] text-muted-foreground leading-tight">{d.description}</p>
              </div>
            )) : (
              <p className="text-xs text-muted-foreground italic">No primary drivers identified.</p>
            )}
          </div>
        </div>

        {/* Risks */}
        <div className="space-y-3">
          <h3 className="text-[11px] font-bold text-muted-foreground uppercase tracking-widest flex items-center gap-1.5">
            <AlertTriangle className="h-3 w-3 text-amber-500" />
            Identified Risks
          </h3>
          <div className="flex flex-col gap-2">
            {risks.length > 0 ? risks.map((r, i) => (
              <div key={i} className="bg-red-50/30 rounded-lg p-3 border border-red-100/50">
                <p className="text-xs font-semibold text-red-900 mb-0.5">{r.label}</p>
                <p className="text-[11px] text-red-800/80 leading-tight">{r.description}</p>
              </div>
            )) : (
              <div className="bg-emerald-50/30 rounded-lg p-3 border border-emerald-100/50">
                <p className="text-xs font-semibold text-emerald-900">Zero Conflict</p>
                <p className="text-[11px] text-emerald-800/80">No significant risk factors detected.</p>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* LEVEL 3: Recommended Action */}
      <div className="bg-primary/5 rounded-xl p-4 border border-primary/10 flex items-center gap-4">
        <div className="bg-primary text-white p-2 rounded-lg">
          <ClipboardList className="h-4 w-4" />
        </div>
        <div className="flex-1">
          <p className="text-[10px] font-bold text-primary uppercase tracking-widest mb-0.5">Recommended Action</p>
          <p className="text-sm font-medium text-foreground">{recommended_action}</p>
        </div>
        <button className="text-xs font-semibold text-primary/70 hover:text-primary flex items-center gap-1 transition-colors">
          Verify
          <ChevronRight className="h-3 w-3" />
        </button>
      </div>

      {/* LEVEL 4: Sub-Surface Layers (Expandable) */}
      <details className="group border border-border/60 rounded-xl overflow-hidden">
        <summary className="flex items-center justify-between p-3.5 bg-muted/20 cursor-pointer hover:bg-muted/40 transition-colors list-none">
          <div className="flex items-center gap-2">
            <Info className="h-4 w-4 text-muted-foreground" />
            <span className="text-[11px] font-bold uppercase tracking-wider text-muted-foreground">Technical Trace & Metadata</span>
          </div>
          <ChevronDown className="h-4 w-4 text-muted-foreground transition-transform group-open:rotate-180" />
        </summary>
        <div className="p-4 bg-muted/10 border-t border-border/40 space-y-4">
          <div className="grid grid-cols-3 gap-2">
            <div className="bg-white p-2 rounded-lg border border-border/50">
              <span className="block text-[9px] text-muted-foreground uppercase font-bold mb-1">Model Assessment</span>
              <span className="text-[11px] font-mono font-bold bg-muted px-1.5 py-0.5 rounded uppercase tracking-tighter">
                {decision_layers.model_assessment}
              </span>
            </div>
            <div className="bg-white p-2 rounded-lg border border-border/50">
              <span className="block text-[9px] text-muted-foreground uppercase font-bold mb-1">Policy Gate</span>
              <span className="text-[11px] font-mono font-bold bg-muted px-1.5 py-0.5 rounded uppercase tracking-tighter">
                {decision_layers.policy_decision}
              </span>
            </div>
            <div className="bg-white p-2 rounded-lg border border-border/50">
              <span className="block text-[9px] text-muted-foreground uppercase font-bold mb-1">Uncertainty</span>
              <span className="text-[11px] font-mono font-bold bg-muted px-1.5 py-0.5 rounded uppercase tracking-tighter">
                {uncertainty_type}
              </span>
            </div>
          </div>
          
          {ranking_reason && (
            <div className="text-[11px] space-y-1">
              <p className="font-bold text-muted-foreground mb-2">RANKING RATIONALE</p>
              <ul className="list-disc list-inside space-y-1 text-muted-foreground marker:text-primary/40">
                {ranking_reason.data_points.map((pt, i) => (
                  <li key={i}>{pt}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="pt-4 border-t border-border/40 flex items-center justify-between text-[10px] text-muted-foreground/60 font-mono">
            <span>Schema: {metadata?.schema_version || '1.0'}</span>
            <span>Ref: {metadata?.generated_at ? new Date(metadata.generated_at).toLocaleString() : 'N/A'}</span>
          </div>
        </div>
      </details>
    </div>
  );
}
