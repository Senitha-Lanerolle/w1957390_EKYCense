import { useState, useEffect } from 'react';
import { ConsoleLayout } from "@/components/console/ConsoleLayout";
import { DataTable, Column } from "@/components/console/DataTable";
import { SectionCard } from "@/components/console/SectionCard";
import { 
  BarChart, 
  PieChart, 
  TrendingUp, 
  Download, 
  Calendar,
  FileText,
  MousePointer2
} from "lucide-react";
import { Button } from "@/components/ui/button";

export default function Reports() {
  const reports = [
    { name: "Monthly Screening Volume", type: "Operational", issued: "Apr 1, 2026", size: "2.4 MB" },
    { name: "False Positive Analysis - Q1", type: "Accuracy", issued: "Mar 31, 2026", size: "1.1 MB" },
    { name: "Analyst Decision Turnaround", type: "Efficiency", issued: "Mar 15, 2026", size: "850 KB" },
    { name: "High-Risk Concentration Map", type: "Risk", issued: "Mar 01, 2026", size: "5.2 MB" },
  ];

  const columns: Column<any>[] = [
    {
      key: "name",
      header: "Report Name",
      render: (item) => (
        <div className="flex items-center gap-3">
          <div className="h-8 w-8 rounded-lg bg-indigo-50 flex items-center justify-center text-indigo-600">
            <FileText className="h-4 w-4" />
          </div>
          <span className="font-semibold text-foreground">{item.name}</span>
        </div>
      )
    },
    { key: "type", header: "Category", render: (item) => <span className="text-sm">{item.type}</span> },
    { key: "issued", header: "Date Issued", render: (item) => <span className="text-sm text-muted-foreground">{item.issued}</span> },
    { key: "size", header: "File Size", render: (item) => <span className="text-xs font-mono">{item.size}</span> },
    { 
      key: "action", 
      header: "", 
      render: () => (
        <Button variant="ghost" size="sm" className="h-8 w-8 p-0 rounded-lg">
          <Download className="h-3.5 w-3.5 text-muted-foreground" />
        </Button>
      )
    },
  ];

  return (
    <ConsoleLayout>
      <div className="max-w-7xl mx-auto space-y-8">
        <div className="flex items-start justify-between">
          <div>
            <h1 className="text-2xl font-bold text-foreground">Operational Intelligence</h1>
            <p className="text-muted-foreground mt-1 text-sm">Downloadable compliance reports and real-time efficiency analytics.</p>
          </div>
          <div className="flex items-center gap-3">
             <Button variant="outline" className="rounded-xl gap-2">
               <Calendar className="h-4 w-4" />
               Custom Range
             </Button>
             <Button className="rounded-xl gap-2 shadow-md">
               <Download className="h-4 w-4" />
               Export All
             </Button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
           {[
            { label: "Precision", val: "99.2%", delta: "+0.4%", icon: TrendingUp },
            { label: "Avg Review", val: "2.4m", delta: "-12s", icon: MousePointer2 },
            { label: "Matches", val: "14.5%", delta: "Stable", icon: PieChart },
            { label: "Throughput", val: "12k/h", delta: "+1.2k", icon: BarChart },
           ].map((stat, i) => (
            <div key={i} className="bg-white p-5 rounded-2xl border border-border/60 shadow-sm relative overflow-hidden group">
               <div className="absolute top-0 right-0 p-4 opacity-5 group-hover:opacity-10 transition-opacity">
                 <stat.icon className="h-12 w-12" />
               </div>
               <p className="text-[10px] font-bold text-muted-foreground uppercase tracking-wider mb-1">{stat.label}</p>
               <div className="flex items-baseline gap-2">
                  <p className="text-2xl font-bold text-foreground">{stat.val}</p>
                  <span className="text-[10px] font-bold text-emerald-600 bg-emerald-50 px-1.5 py-0.5 rounded">{stat.delta}</span>
               </div>
            </div>
           ))}
        </div>

        <SectionCard title="Generated Compliance Reports" accent="blue">
           <DataTable data={reports} columns={columns} />
        </SectionCard>
      </div>
    </ConsoleLayout>
  );
}
