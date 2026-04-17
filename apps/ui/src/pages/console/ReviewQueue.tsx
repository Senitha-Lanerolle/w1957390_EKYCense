import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { cn } from '@/lib/utils';
import { ConsoleLayout } from '@/components/console/ConsoleLayout';
import { DataTable, Column } from '@/components/console/DataTable';
import { SectionCard } from '@/components/console/SectionCard';
import { StatusPill } from '@/components/console/StatusPill';
import { listCases, type CaseResponse } from '@/lib/api';
import { formatDistanceToNow } from 'date-fns';
import { Button } from '@/components/ui/button';
import { 
  Filter, 
  Search, 
  ArrowRight, 
  Clock, 
  AlertCircle,
  Inbox,
  CheckCircle2
} from 'lucide-react';

export default function ReviewQueue() {
  const navigate = useNavigate();
  const [cases, setCases] = useState<CaseResponse[]>([]);
  const [loading, setLoading] = useState(true);

  const fetchQueueData = async () => {
    try {
      setLoading(true);
      const allCases = await listCases(100);
      const queue = allCases.filter(c => 
        ["OPEN", "IN_REVIEW", "REOPENED", "PENDING_SUPERVISOR"].includes(c.review_status)
      );
      setCases(queue);
    } catch (e) {
      console.error("Queue fetch failed", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchQueueData();
  }, []);

  const columns: Column<CaseResponse>[] = [
    {
      key: 'case',
      header: 'Subject / Case ID',
      render: (item) => (
        <div className="flex flex-col">
          <span className="font-semibold text-foreground">{item.full_name}</span>
          <span className="text-[10px] text-muted-foreground font-mono uppercase tracking-tight">#{item.id}</span>
        </div>
      )
    },
    {
      key: 'country',
      header: 'Jurisdiction',
      render: (item) => <span className="text-xs font-medium uppercase text-muted-foreground">{item.country || 'Global'}</span>
    },
    {
      key: 'decision',
      header: 'Policy Result',
      render: (item) => <StatusPill type="decision" value={item.decision} size="sm" />
    },
    {
      key: 'risk',
      header: 'Risk Level',
      render: (item) => <StatusPill type="risk" value={item.risk_level} size="sm" />
    },
    {
      key: 'status',
      header: 'Queue Status',
      render: (item) => <StatusPill type="review" value={item.review_status} size="sm" />
    },
    {
      key: 'created',
      header: 'Age',
      render: (item) => (
        <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <Clock className="h-3 w-3" />
          {item.created_at ? formatDistanceToNow(new Date(item.created_at), { addSuffix: true }) : '—'}
        </div>
      )
    },
    {
      key: 'action',
      header: '',
      render: (item) => (
        <Button 
          variant="ghost" 
          size="sm" 
          onClick={(e) => {
            e.stopPropagation();
            navigate(`/console/cases/${item.id}`);
          }}
          className="text-primary hover:text-primary hover:bg-primary/5 font-bold text-xs"
        >
          Review
          <ArrowRight className="h-3 w-3 ml-1.5" />
        </Button>
      )
    }
  ];

  const highPriorityCount = cases.filter(c => c.risk_level === 'HIGH').length;

  return (
    <ConsoleLayout>
      <div className="max-w-[1600px] mx-auto space-y-8">
        <div className="flex items-start justify-between">
          <div>
            <h1 className="text-2xl font-bold text-foreground flex items-center gap-2">
              <Inbox className="h-6 w-6 text-primary" />
              Review Queue
            </h1>
            <p className="text-muted-foreground mt-1 text-sm">Prioritized action list for compliance analysts.</p>
          </div>
          <div className="flex items-center gap-3">
             <Button variant="outline" className="rounded-xl gap-2 text-xs font-bold border-slate-200">
                <Filter className="h-3.5 w-3.5" />
                Filter Queue
             </Button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
           {[
            { label: "Queue Depth", val: cases.length, icon: Inbox, color: "text-foreground" },
            { label: "Critical Priority", val: highPriorityCount, icon: AlertCircle, color: "text-amber-600" },
            { label: "Avg Aging", val: "4.2h", icon: Clock, color: "text-foreground" },
            { label: "SLA Health", val: "98.4%", icon: CheckCircle2, color: "text-emerald-600" },
           ].map((stat, i) => (
            <div key={i} className="bg-white p-5 rounded-2xl border border-border/60 shadow-sm">
               <p className="text-[10px] font-bold text-muted-foreground uppercase tracking-wider mb-1">{stat.label}</p>
               <div className="flex items-baseline gap-2">
                  <p className={cn("text-2xl font-bold", stat.color)}>{stat.val}</p>
                  {stat.label === 'SLA Health' && <CheckCircle2 className="h-4 w-4 text-emerald-500" />}
               </div>
            </div>
           ))}
        </div>

        <SectionCard title="Actionable Cases" accent="lavender">
           <div className="min-h-[500px]">
              {loading ? (
                <div className="p-12 text-center text-muted-foreground animate-pulse font-medium">Refreshing queue status...</div>
              ) : (
                <DataTable 
                  data={cases} 
                  columns={columns} 
                  onRowClick={(item) => navigate(`/console/cases/${item.id}`)}
                />
              )}
           </div>
        </SectionCard>
      </div>
    </ConsoleLayout>
  );
}
