using System;
using System.Collections.Generic;
using System.Data;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Derma.Domain
{

    public class Detection {
        public Guid Id { get; set; }
        public Guid AnalysisResultId { get; set; }
        public string ClassName { get; set; }
        public double[] Bbox { get; set; } // [12.32,213.32,132.23,23.0]
        public double Confidence { get; set; }

    }
    public class AnalysisResult

    {
        public Guid Id { get; set; }
        public Guid SkinAnalysisId { get; set; }
        public double AcneScore { get; set; }
        public int AcneCount { get; set; }
        public string? OutputImageUrl { get; set; }
        public bool? TtaApplied { get; set; }
        public bool? sahi_applied { get; set; }
        public ICollection<Detection> Detections { get; set; } = new List<Detection>();


    }
}
