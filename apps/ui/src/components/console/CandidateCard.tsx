import React from 'react';
import { cn } from '@/lib/utils';
import { Shield, AlertCircle, CheckCircle2, Languages, ArrowRight } from 'lucide-react';

interface Driver {
  label: string;
  description: string;
}

interface Risk {
  label: string;
  description: string;
}

interface CandidateHit {
  person_id: string;
  matched_name: string;
  dataset?: string;
  lexical_similarity: float;
  semantic_similarity: float;
  fuzzy_score: float;
  decision: string;
  is_alias?: boolean;
  alias_type?: string;
  primary_name?: string;
  ranking_reason?: {
    summary: string;
    data_points: string[];
    feature_basis: string[];
  };
}

interface CandidateCardProps {
  candidate: CandidateHit;
  rank: number;
  isSelected?: boolean;
  onClick?: () => void;
}

export function CandidateCard({ candidate, rank, isSelected, onClick }: CandidateCardProps) {
  const isMatch = candidate.decision === 'MATCH';
  const isPartial = candidate.decision === 'PARTIAL_MATCH';
  
  // Script detection (simple heuristic for badge)
  const isArabic = /[\u0600-\u06FF]/.test(candidate.matched_name);
  const scriptBadge = isArabic ? 'ARABIC' : 'LATIN';

  return (
    <div 
      onClick={onClick}
      className={cn(
        "group relative overflow-hidden transition-all duration-300 cursor-pointer",
        "bg-white border rounded-xl p-4",
        "hover:shadow-md hover:border-primary/20",
        isSelected ? "ring-2 ring-primary border-transparent shadow-md" : "border-border shadow-sm"
      )}
    >
      {/* Rank Indicator */}
      <div className="absolute top-4 right-4 text-xs font-mono text-muted-foreground bg-secondary/50 px-2 py-0.5 rounded-full">
        Rank {rank}
      </div>

      <div className="flex flex-col gap-3">
        {/* Header: Name & Script */}
        <div className="flex items-center gap-2">
          <h3 className="font-semibold text-foreground text-sm truncate max-w-[200px]">
            {candidate.matched_name}
          </h3>
          <span className="text-[10px] font-bold tracking-tight px-1.5 py-0.5 rounded bg-muted text-muted-foreground border border-border">
            {scriptBadge}
          </span>
        </div>

        {/* Primary Name (if alias) */}
        {candidate.is_alias && candidate.primary_name && (
          <div className="text-[11px] text-muted-foreground flex items-center gap-1">
            <Languages className="h-3 w-3" />
            <span>AKA {candidate.primary_name}</span>
          </div>
        )}

        {/* Structured Evidence Summary */}
        {candidate.ranking_reason && (
          <div className="bg-muted/30 rounded-lg p-2.5 border border-border/50">
            <p className="text-[11px] font-medium text-foreground leading-relaxed">
              {candidate.ranking_reason.summary}
            </p>
          </div>
        )}

        {/* Score visualization (Minimal) */}
        <div className="flex items-center gap-4 mt-1">
          <div className="flex flex-col items-start">
            <span className="text-[9px] uppercase tracking-wider text-muted-foreground font-bold">Lexical</span>
            <span className="text-xs font-semibold">{(candidate.lexical_similarity * 100).toFixed(0)}%</span>
          </div>
          <div className="flex flex-col items-start border-l border-border pl-4">
            <span className="text-[9px] uppercase tracking-wider text-muted-foreground font-bold">Semantic</span>
            <span className="text-xs font-semibold">{(candidate.semantic_similarity * 100).toFixed(0)}%</span>
          </div>
          <div className="flex flex-col items-start border-l border-border pl-4">
            <span className="text-[9px] uppercase tracking-wider text-muted-foreground font-bold">Fuzzy</span>
            <span className={cn(
              "text-xs font-bold",
              candidate.fuzzy_score > 0.8 ? "text-emerald-600" : "text-amber-600"
            )}>
              {(candidate.fuzzy_score * 100).toFixed(0)}%
            </span>
          </div>
        </div>

        {/* Decision Badge */}
        <div className="pt-2 flex items-center justify-between border-t border-border/40">
          <div className="flex items-center gap-1.5">
            {isMatch ? (
              <AlertCircle className="h-3.5 w-3.5 text-red-500" />
            ) : (
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
            )}
            <span className={cn(
              "text-[10px] font-bold uppercase tracking-wide",
              isMatch ? "text-red-600" : isPartial ? "text-amber-600" : "text-emerald-600"
            )}>
              {candidate.decision.replace('_', ' ')}
            </span>
          </div>
          
          <ArrowRight className="h-3 w-3 text-muted-foreground transition-transform group-hover:translate-x-1" />
        </div>
      </div>
    </div>
  );
}
