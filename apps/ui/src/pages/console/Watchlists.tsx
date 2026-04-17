import { useState, useEffect } from 'react';
import { ConsoleLayout } from "@/components/console/ConsoleLayout";
import { DataTable, Column } from "@/components/console/DataTable";
import { SectionCard } from "@/components/console/SectionCard";
import { Shield, Search, Globe, Filter, Plus, Database } from "lucide-react";
import { Button } from "@/components/ui/button";

export default function Watchlists() {
  const sources = [
    { name: "OFAC SDN", type: "Sanctions", entries: "14,203", status: "Connected", sync: "2m ago" },
    { name: "EU Financial Sanctions", type: "Sanctions", entries: "8,491", status: "Connected", sync: "15m ago" },
    { name: "UN Consolidated List", type: "Sanctions", entries: "1,102", status: "Connected", sync: "1h ago" },
    { name: "HMT Consolidated", type: "Sanctions", entries: "3,822", status: "Connected", sync: "4h ago" },
    { name: "Internal Blacklist", type: "Institutional", entries: "452", status: "Connected", sync: "Real-time" },
  ];

  const columns: Column<any>[] = [
    {
      key: "name",
      header: "Source Name",
      render: (item) => (
        <div className="flex items-center gap-3">
          <div className="h-8 w-8 rounded-lg bg-primary/10 flex items-center justify-center text-primary">
            <Database className="h-4 w-4" />
          </div>
          <span className="font-semibold text-foreground">{item.name}</span>
        </div>
      )
    },
    { key: "type", header: "Classification", render: (item) => <span className="text-sm">{item.type}</span> },
    { 
      key: "entries", 
      header: "Active Records",
      render: (item) => <span className="font-mono text-xs">{item.entries}</span>
    },
    { 
      key: "status", 
      header: "Connection",
      render: (item) => (
        <div className="flex items-center gap-1.5">
          <div className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
          <span className="text-xs font-medium text-emerald-700">{item.status}</span>
        </div>
      )
    },
    { key: "sync", header: "Last Sync", render: (item) => <span className="text-muted-foreground italic text-xs">{item.sync}</span> },
  ];

  return (
    <ConsoleLayout>
      <div className="max-w-7xl mx-auto space-y-8">
        <div className="flex items-start justify-between">
          <div>
            <h1 className="text-2xl font-bold text-foreground">Global Watchlists</h1>
            <p className="text-muted-foreground mt-1 text-sm">Active screening sources and institutional blacklist monitoring.</p>
          </div>
          <Button className="rounded-xl gap-2 shadow-md">
            <Plus className="h-4 w-4" />
            Connect Source
          </Button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="bg-white p-5 rounded-2xl border border-border/60 shadow-sm">
            <p className="text-[10px] font-bold text-muted-foreground uppercase tracking-wider mb-1">Total Records</p>
            <p className="text-2xl font-bold text-foreground">276,402</p>
          </div>
          <div className="bg-white p-5 rounded-2xl border border-border/60 shadow-sm">
            <p className="text-[10px] font-bold text-muted-foreground uppercase tracking-wider mb-1">Active Sources</p>
            <p className="text-2xl font-bold text-foreground">14</p>
          </div>
          <div className="bg-white p-5 rounded-2xl border border-border/60 shadow-sm">
             <p className="text-[10px] font-bold text-muted-foreground uppercase tracking-wider mb-1">Last Update</p>
             <p className="text-2xl font-bold text-foreground">2 min ago</p>
          </div>
        </div>

        <SectionCard title="Connected Data Streams" accent="mint">
           <DataTable data={sources} columns={columns} />
        </SectionCard>
      </div>
    </ConsoleLayout>
  );
}
