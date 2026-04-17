import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { cn } from '@/lib/utils';
import { ConsoleLayout } from '@/components/console/ConsoleLayout';
import { StatCard } from '@/components/console/StatCard';
import { SectionCard } from '@/components/console/SectionCard';
import { DataTable, Column } from '@/components/console/DataTable';
import { StatusPill } from '@/components/console/StatusPill';
import { 
  FileText, 
  Search, 
  AlertTriangle, 
  CheckCircle2, 
  ArrowRight,
  Shield,
  Zap,
  Activity,
  BarChart3
} from 'lucide-react';
import { listCases, type CaseResponse } from '@/lib/api';
import { formatDistanceToNow } from 'date-fns';
import { Button } from '@/components/ui/button';

export default function ConsoleOverview() {
  const navigate = useNavigate();
  const [stats, setStats] = useState<any>(null);
  const [recentCases, setRecentCases] = useState<CaseResponse[]>([]);
  const [loading, setLoading] = useState(true);

  const fetchDashboardData = async () => {
    try {
      setLoading(true);
      // Fetch stats
      const statsRes = await fetch("http://127.0.0.1:8000/api/v1/cases-stats");
      if (statsRes.ok) {
        setStats(await statsRes.json());
      }
      
      // Fetch recent cases
      const cases = await listCases(10);
      setRecentCases(cases);
    } catch (e) {
      console.error("Dashboard data fetch failed", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDashboardData();
  }, []);

  const columns: Column<CaseResponse>[] = [
    {
      key: 'case',
      header: 'Subject Reference',
      render: (item) => (
        <div className="flex items-center gap-3">
          <div className="h-8 w-8 rounded-lg bg-slate-100 flex items-center justify-center text-slate-400 group-hover:text-primary transition-colors">
            <FileText className="h-4 w-4" />
          </div>
          <div>
            <p className="font-semibold text-foreground leading-none">{item.full_name}</p>
            <p className="text-[10px] font-mono text-muted-foreground mt-1 uppercase tracking-tighter">ID: {item.id}</p>
          </div>
        </div>
      )
    },
    {
      key: 'country',
      header: 'Jurisdiction',
      render: (item) => (
        <span className="text-xs font-medium text-muted-foreground uppercase">{item.country || 'Global'}</span>
      )
    },
    {
      key: 'decision',
      header: 'System Decision',
      render: (item) => <StatusPill type="decision" value={item.decision} size="sm" />
    },
    {
      key: 'status',
      header: 'Workflow State',
      render: (item) => <StatusPill type="review" value={item.review_status} size="sm" />
    },
    {
      key: 'created',
      header: 'Screened',
      render: (item) => (
        <span className="text-[11px] text-muted-foreground font-medium">
          {item.created_at ? formatDistanceToNow(new Date(item.created_at), { addSuffix: true }) : '—'}
        </span>
      )
    }
  ];

  return (
    <ConsoleLayout>
      <div className="max-w-[1600px] mx-auto space-y-10">
        {/* Dashboard Executive Header */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 pb-6 border-b border-border/60">
          <div>
            <div className="flex items-center gap-2 mb-2 text-primary font-bold text-xs uppercase tracking-[0.2em]">
               <Zap className="h-3.5 w-3.5 fill-primary" />
               Operational Monitor
            </div>
            <h1 className="text-3xl font-extrabold text-foreground tracking-tight">Console Overview</h1>
            <p className="text-muted-foreground mt-1 text-sm max-w-2xl">
              Real-time intelligence monitor for the EKYCense forensic verification engine. 
              Reviewing live status across all stratified identity probe sets.
            </p>
          </div>
          <div className="flex items-center gap-3">
             <div className="text-right hidden xl:block">
                <p className="text-[10px] uppercase font-bold text-muted-foreground tracking-widest">Engine Status</p>
                <p className="text-xs font-mono font-bold text-emerald-600">PRODUCTION v3.2 ACTIVE</p>
             </div>
             <Button
                onClick={() => navigate('/console/cases')}
                className="rounded-xl shadow-lg shadow-primary/10 px-6 font-bold"
              >
                Launch Verification
              </Button>
          </div>
        </div>

        {/* Premium Stat Blocks */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          <StatCard
            title="Total Screened"
            value={stats?.total_cases ?? "—"}
            icon={Shield}
            variant="default"
          />
          <StatCard
            title="Awaiting Review"
            value={stats?.open_reviews ?? "—"}
            icon={Activity}
            variant="info"
          />
          <StatCard
            title="High Risk Match"
            value={stats?.high_risk_matches ?? "—"}
            icon={AlertTriangle}
            variant="warning"
          />
          <StatCard
            title="Resolved Today"
            value={stats?.resolved_today ?? "—"}
            icon={CheckCircle2}
            variant="success"
          />
        </div>

        <div className="grid grid-cols-12 gap-8 items-start">
           {/* Main Column (8/12) */}
           <div className="col-span-12 lg:col-span-8 space-y-8">
              <SectionCard
                title="Recent Case Intelligence"
                accent="blue"
                headerAction={
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => navigate('/console/cases')}
                    className="text-xs font-bold text-primary hover:bg-primary/5"
                  >
                    View History
                    <ArrowRight className="h-3.5 w-3.5 ml-1.5" />
                  </Button>
                }
              >
                <div className="mt-2 min-h-[400px]">
                  {loading ? (
                    <div className="p-8 text-center text-muted-foreground animate-pulse">Synchronizing with forensic database...</div>
                  ) : (
                    <DataTable
                      data={recentCases}
                      columns={columns}
                      onRowClick={(item) => navigate(`/console/cases/${item.id}`)}
                    />
                  )}
                </div>
              </SectionCard>
           </div>

           {/* Sidebar Column (4/12) */}
           <div className="col-span-12 lg:col-span-4 space-y-8">
              <div className="bg-slate-900 rounded-2xl p-6 text-white shadow-2xl relative overflow-hidden">
                 <div className="absolute top-0 right-0 p-6 opacity-10">
                    <BarChart3 className="h-24 w-24" />
                 </div>
                 <h3 className="text-sm font-bold uppercase tracking-widest text-slate-400 mb-6 flex items-center gap-2">
                    <Zap className="h-4 w-4 text-primary fill-primary" />
                    Outcome Distribution
                 </h3>
                 <div className="space-y-4 relative z-10">
                    {stats?.outcome_distribution ? Object.entries(stats.outcome_distribution).map(([key, val]: any) => {
                       const percent = Math.round((val / (stats.total_cases || 1)) * 100);
                       return (
                        <div key={key} className="space-y-1.5">
                            <div className="flex justify-between text-xs font-bold">
                               <span className="text-slate-200">{key.replace('_', ' ')}</span>
                               <span>{percent}%</span>
                            </div>
                            <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
                               <div 
                                className={cn(
                                    "h-full transition-all duration-1000",
                                    key === 'MATCH' ? 'bg-red-500' : key === 'PARTIAL_MATCH' ? 'bg-amber-500' : 'bg-emerald-500'
                                )} 
                                style={{ width: `${percent}%` }} 
                               />
                            </div>
                        </div>
                       );
                    }) : (
                        <p className="text-slate-500 italic text-xs">Aggregating historical results...</p>
                    )}
                 </div>
              </div>

              <div className="bg-white rounded-2xl border border-border/60 p-6 shadow-sm">
                 <h3 className="text-sm font-bold text-foreground mb-4">Quick Governance Actions</h3>
                 <div className="grid grid-cols-1 gap-3">
                    <Button variant="outline" onClick={() => navigate('/console/review-queue')} className="justify-start rounded-xl py-6 border-slate-200 hover:bg-slate-50 transition-all group">
                       <div className="h-8 w-8 rounded-lg bg-blue-50 flex items-center justify-center text-blue-600 mr-3 group-hover:scale-110 transition-transform">
                          <Search className="h-4 w-4" />
                       </div>
                       <div className="text-left">
                          <p className="text-sm font-bold">Clear Pending Queue</p>
                          <p className="text-[10px] text-muted-foreground uppercase">{stats?.open_reviews || 0} reviews awaiting attention</p>
                       </div>
                    </Button>
                    <Button variant="outline" onClick={() => navigate('/console/audit')} className="justify-start rounded-xl py-6 border-slate-200 hover:bg-slate-50 transition-all group">
                       <div className="h-8 w-8 rounded-lg bg-indigo-50 flex items-center justify-center text-indigo-600 mr-3 group-hover:scale-110 transition-transform">
                          <Shield className="h-4 w-4" />
                       </div>
                       <div className="text-left">
                          <p className="text-sm font-bold">Audit Governance Log</p>
                          <p className="text-[10px] text-muted-foreground uppercase">Review system overrides & notes</p>
                       </div>
                    </Button>
                 </div>
              </div>

              <div className="rounded-2xl border border-dashed border-border/80 p-6">
                 <h4 className="text-xs font-bold text-muted-foreground uppercase tracking-widest mb-3">Analyst Alert</h4>
                 <p className="text-sm text-foreground leading-relaxed">
                    EKYCense Phase D is currently running in a locked forensic state. 
                    Avoid changes to scoring thresholds until the current certification cycle is completed.
                 </p>
              </div>
           </div>
        </div>
      </div>
    </ConsoleLayout>
  );
}
