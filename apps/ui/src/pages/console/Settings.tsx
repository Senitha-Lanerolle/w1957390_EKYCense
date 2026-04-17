import { useState, useEffect } from 'react';
import { ConsoleLayout } from "@/components/console/ConsoleLayout";
import { SectionCard } from "@/components/console/SectionCard";
import { Button } from "@/components/ui/button";
import { 
  User, 
  Shield, 
  Clock, 
  Bell, 
  Database, 
  Lock, 
  Eye, 
  Settings as SettingsIcon,
  ChevronRight
} from "lucide-react";

export default function Settings() {
  const sections = [
    {
      title: "Review Workflow",
      icon: Clock,
      items: [
        { label: "Auto-assignment", value: "Enabled", desc: "Round-robin assignment for new cases" },
        { label: "Resolution Threshold", value: "0.85", desc: "Confidence score required for auto-clear" },
      ]
    },
    {
      title: "Case Retention",
      icon: Database,
      items: [
        { label: "Standard Cases", value: "7 Years", desc: "Storage duration for cleared/no-match cases" },
        { label: "High Risk Evidence", value: "Indefinite", desc: "Storage for confirmed matches and escalations" },
      ]
    },
    {
      title: "Data Masking",
      icon: Eye,
      items: [
        { label: "PII Visibility", value: "Masked", desc: "Hide sensitive fields in overview grids" },
        { label: "Analyst Access", value: "Level 2", desc: "Full decryption rights for senior analysts" },
      ]
    },
    {
      title: "Security & Governance",
      icon: Shield,
      items: [
        { label: "MFA Requirement", value: "Enforced", desc: "Mandatory multi-factor for all compliance users" },
        { label: "Audit Log Export", value: "Daily", desc: "Automatic S3 export of governance events" },
      ]
    }
  ];

  return (
    <ConsoleLayout>
      <div className="max-w-4xl mx-auto space-y-8">
        <div>
          <h1 className="text-2xl font-bold text-foreground">Platform Settings</h1>
          <p className="text-muted-foreground mt-1 text-sm">Configure environment defaults and compliance governance policies.</p>
        </div>

        <div className="grid grid-cols-1 gap-6">
          {sections.map((section, idx) => (
            <SectionCard key={idx} title={section.title}>
              <div className="divide-y divide-border/40">
                {section.items.map((item, i) => (
                  <div key={i} className="py-4 flex items-center justify-between group cursor-pointer hover:bg-slate-50/50 -mx-4 px-4 transition-colors">
                    <div>
                      <p className="text-sm font-semibold text-foreground">{item.label}</p>
                      <p className="text-xs text-muted-foreground">{item.desc}</p>
                    </div>
                    <div className="flex items-center gap-4">
                      <span className="text-xs font-mono font-bold bg-muted px-2 py-0.5 rounded text-muted-foreground">{item.value}</span>
                      <ChevronRight className="h-4 w-4 text-muted-foreground/30 group-hover:text-primary transition-colors" />
                    </div>
                  </div>
                ))}
              </div>
            </SectionCard>
          ))}
        </div>

        <div className="pt-6 border-t flex justify-end gap-3">
          <Button variant="outline" className="rounded-xl">Cancel Changes</Button>
          <Button className="rounded-xl px-8 shadow-md">Apply Configuration</Button>
        </div>
      </div>
    </ConsoleLayout>
  );
}
