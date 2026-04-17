import React from 'react';
import { cn } from '@/lib/utils';
import { 
  FileText, 
  User, 
  Clock, 
  ArrowRight, 
  CheckCircle2, 
  XCircle, 
  MessageSquare,
  ShieldCheck,
  RotateCcw,
  LucideIcon
} from 'lucide-react';

interface Note {
  id: number;
  note: string;
  author: string;
  created_at: string;
  type: 'note';
}

interface AuditLog {
  id: number;
  timestamp: string;
  actor: string;
  action: string;
  previous_value?: any;
  new_value?: any;
  justification?: string;
  type: 'audit';
}

interface ActivityFeedProps {
  notes: any[];
  auditLogs: any[];
  className?: string;
}

const ACTION_CONFIG: Record<string, { icon: LucideIcon; color: string; label: string }> = {
  STATUS_CHANGE: { icon: Clock, color: 'text-blue-500', label: 'Status changed' },
  FINAL_DECISION: { icon: ShieldCheck, color: 'text-emerald-500', label: 'Decision submitted' },
  REOPENED: { icon: RotateCcw, color: 'text-indigo-500', label: 'Case reopened' },
  NOTE_ADDED: { icon: MessageSquare, color: 'text-muted-foreground', label: 'Note added' },
  INITIAL_CREATION: { icon: FileText, color: 'text-muted-foreground', label: 'Case initialized' }
};

export function ActivityFeed({ notes, auditLogs, className }: ActivityFeedProps) {
  // Combine and sort by timestamp
  const feed = [
    ...notes.map(n => ({ ...n, type: 'note' as const, ts: new Date(n.created_at).getTime() })),
    ...auditLogs.map(a => ({ ...a, type: 'audit' as const, ts: new Date(a.timestamp).getTime() }))
  ].sort((a, b) => b.ts - a.ts);

  return (
    <div className={cn("space-y-6 relative before:absolute before:left-3 before:top-2 before:bottom-2 before:w-px before:bg-border/60", className)}>
      {feed.map((item, i) => {
        if (item.type === 'note') {
          return (
            <div key={`note-${item.id}`} className="relative pl-8 group">
              <div className="absolute left-0 top-1.5 p-1 bg-white border border-border rounded-full shadow-sm group-hover:border-primary/30 transition-colors">
                <MessageSquare className="h-3.5 w-3.5 text-muted-foreground" />
              </div>
              <div className="flex flex-col gap-1.5 bg-muted/30 rounded-lg p-3 border border-border/40 hover:bg-muted/50 transition-colors">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold text-foreground flex items-center gap-1.5">
                    <User className="h-3 w-3" />
                    {item.author}
                  </span>
                  <span className="text-[10px] text-muted-foreground font-mono">
                    {new Date(item.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                  </span>
                </div>
                <p className="text-sm text-foreground leading-relaxed">
                  {item.note}
                </p>
              </div>
            </div>
          );
        }

        const config = ACTION_CONFIG[item.action] || { icon: Clock, color: 'text-muted-foreground', label: item.action };
        const Icon = config.icon;

        return (
          <div key={`audit-${item.id}`} className="relative pl-8 group">
            <div className={cn(
              "absolute left-0 top-1.5 p-1 bg-white border rounded-full shadow-sm group-hover:border-primary/30 transition-colors",
              "border-border"
            )}>
              <Icon className={cn("h-3.5 w-3.5", config.color)} />
            </div>
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between">
                 <div className="flex items-center gap-2">
                    <span className="text-[11px] font-bold text-foreground">{config.label}</span>
                    <span className="text-[10px] text-muted-foreground">by {item.actor}</span>
                 </div>
                 <span className="text-[10px] text-muted-foreground font-mono">
                    {new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                 </span>
              </div>
              
              {/* Specialized rendering for status changes */}
              {item.action === 'STATUS_CHANGE' && item.previous_value && item.new_value && (
                <div className="flex items-center gap-2 px-2.5 py-1.5 bg-muted/20 border border-border/40 rounded-md max-w-fit">
                  <span className="text-[10px] uppercase font-bold text-muted-foreground/60 tracking-tight">{item.previous_value.status}</span>
                  <ArrowRight className="h-3 w-3 text-muted-foreground/40" />
                  <span className="text-[10px] uppercase font-bold text-blue-600 bg-blue-50 px-1.5 py-0.5 rounded tracking-tight">{item.new_value.status}</span>
                </div>
              )}

              {/* Justification rendering */}
              {item.justification && (
                <div className="bg-primary/5 border-l-2 border-primary/20 p-2.5 rounded-r-md">
                   <p className="text-[11px] font-bold text-primary/70 uppercase tracking-widest mb-1">Justification</p>
                   <p className="text-xs text-foreground/80 leading-relaxed italic">"{item.justification}"</p>
                </div>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
