using System.ComponentModel.DataAnnotations;

namespace Derma.Domain
{
    public enum AnalysisStatus { Pending, Processing, Completed, Failed }
    public enum Tag
    {
        PoczatekCyklu,
        SloneJedzenie,
        OstreJedzenie,
        FastFood,
        Alkohol
    }
    public class SkinAnalysisTag
    {
        public Guid Id { get; set; }
        public Guid SkinAnalysisId { get; set; }
        public Tag Tag { get; set; }
    }
    public class SkinAnalysis
    {
        public Guid Id { get; set; }
        public Guid UserId { get; set; }
        public string? Notes { get; set; }
        public string ImageUrl {  get; set; }
        public DateTime UploadDate { get; set; }
        public AnalysisStatus Status { get; set; }
        public ICollection<SkinAnalysisTag> Tags { get; set; } = new List<SkinAnalysisTag>();
        public AnalysisResult? Result { get; set; }
    }
}
