using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Derma.Domain
{
    public enum Category
    {
        Cleanser,
        Toner,
        Moisturizer, 
        Serum,       
        Sunscreen,     
        Treatment,
        Other
    }
    public class CosmeticUsage
    {
        public Guid Id { get; set; }
        public Guid UserId { get; set; }
        public required string ProductName { get; set; }
        public required Category Category { get; set; }
        public DateTime StartDate { get; set; }
        public DateTime? EndDate { get; set; }
        public string? Frequency { get; set; }
        public string? Notes { get; set; }
    }
    

}
