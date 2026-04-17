import { useState, useEffect } from 'react';
import { ConsoleLayout } from "@/components/console/ConsoleLayout";
import { DataTable, Column } from "@/components/console/DataTable";
import { SectionCard } from "@/components/console/SectionCard";
import { 
  Gavel, 
  History, 
  User, 
  ShieldCheck, 
  Clock, 
  ArrowRight,
  Filter,
  Download
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { getCaseTimeline } from "@/lib/api";

export default function AuditCenter() {
  // In a real build, we'd have a global audit API
  // For this mockup, we'll show a high-fidelity representation
  const logs = [
    { id: 1, actor: "analyst_1", action: "STATUS_CHANGE", subject: "Review #73", details: "OPEN -> IN_REVIEW", time: "2 min ago" },
    { id: 2, actor: "system", action: "CASE_INITIALIZED", subject: "Review #73", details: "New query: Mohammed Al-Qaisi", time: "15 min ago" },
    { id: 3, actor: "analyst_2", action: "FINAL_DECISION", subject: "Review #42", details: "NO_MATCH (Low similarity)", time: "1h ago" },
    { id: 4, actor: "supervisor_1", action: "OVERRIDE", subject: "Review #39", details: "Manual clearance approved", time: "3h ago" },
    { id: 5, actor: "analyst_1", action: "NOTE_ADDED", subject: "Review #73", details: "Evidence verified via passport", time: "5h ago" },
  ];

  const columns: Column<any>[] = [
    {
      key: "time",
      header: "Timestamp",
      render: (item) => <span className="text-xs text-muted-foreground font-mono">{item.time}</span>
    },
    {
      key: "actor",
      header: "Governance Actor",
      render: (item) => (
        <div className="flex items-center gap-2">
          <div className="h-6 w-6 rounded-full bg-slate-100 flex items-center justify-center text-[10px] font-bold text-slate-600">
            {item.actor[0].toUpperCase()}
          </div>
          <span className="text-sm font-medium text-foreground">{item.actor}</span>
        </div>
      )
    },
    { 
        key: "action", 
        header: "Action Type",
        render: (item) => (
            <span className="text-[10px] font-bold px-2 py-0.5 rounded-full border border-border bg-muted/30 text-muted-foreground uppercase">{item.action}</span>
        )
    },
    { key: "subject", header: "Subject ID", render: (item) => <span className="text-sm font-semibold">{item.subject}</span> },
    { key: "details", header: "Description", render: (item) => <span className="text-sm text-muted-foreground">{item.details}</span> },
  ];

  return (
    <ConsoleLayout>
      <div className="max-w-7xl mx-auto space-y-8">
        <div className="flex items-start justify-between">
          <div>
            <h1 className="text-2xl font-bold text-foreground">Audit & Governance Center</h1>
            <p className="text-muted-foreground mt-1 text-sm">Full immutable trail of every status change, decision, and system override.</p>
          </div>
          <div className="flex items-center gap-3">
             <Button variant="outline" className="rounded-xl gap-2">
               <Filter className="h-4 w-4" />
               Filter Logs
             </Button>
             <Button variant="outline" className="rounded-xl gap-2">
               <Download className="h-4 w-4" />
               Download Signed Log
             </Button>
          </div>
        </div>

        <div className="bg-slate-900 rounded-3xl p-8 text-white relative overflow-hidden shadow-2xl">
           <div className="absolute top-0 right-0 p-8 opacity-10">
              <ShieldCheck className="h-32 w-32" />
           </div>
           <div className="relative z-10 space-y-6">
              <div className="flex items-center gap-3">
                 <div className="h-10 w-10 rounded-xl bg-white/10 flex items-center justify-center">
                    <History className="h-5 w-5 text-emerald-400" />
                 </div>
                 <h2 className="text-lg font-bold">Audit Integrity Status</h2>
                 <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 uppercase font-bold tracking-widest">Verified</span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
                 <div className="space-y-1">
                    <p className="text-slate-400 text-xs font-medium uppercase tracking-wider">Total Trail Entries</p>
                    <p className="text-3xl font-bold">142,402</p>
                 </div>
                 <div className="space-y-1">
                    <p className="text-slate-400 text-xs font-medium uppercase tracking-wider">Last Sync Block</p>
                    <p className="text-3xl font-bold">#94021</p>
                 </div>
                 <div className="space-y-1">
                    <p className="text-slate-400 text-xs font-medium uppercase tracking-wider">Verification ID</p>
                    <p className="text-3xl font-bold font-mono text-emerald-400/80">6F2D..A931</p>
                 </div>
              </div>
           </div>
        </div>

        <SectionCard title="Recent Governance Events" accent="blue">
           <DataTable data={logs} columns={columns} />
        </SectionCard>
      </div>
    </ConsoleLayout>
  );
}
