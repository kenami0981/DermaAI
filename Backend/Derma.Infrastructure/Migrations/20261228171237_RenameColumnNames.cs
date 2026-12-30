using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Derma.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class RenameColumnNames : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropForeignKey(
                name: "FK_AnalysisResult_SkinAnalysis_skinAnalysisId",
                table: "AnalysisResult");

            migrationBuilder.DropForeignKey(
                name: "FK_CosmeticUsage_AspNetUsers_userId",
                table: "CosmeticUsage");

            migrationBuilder.DropForeignKey(
                name: "FK_SkinAnalysis_AspNetUsers_userId",
                table: "SkinAnalysis");

            migrationBuilder.RenameColumn(
                name: "userId",
                table: "SkinAnalysis",
                newName: "UserId");

            migrationBuilder.RenameColumn(
                name: "uploadDate",
                table: "SkinAnalysis",
                newName: "UploadDate");

            migrationBuilder.RenameColumn(
                name: "notes",
                table: "SkinAnalysis",
                newName: "Notes");

            migrationBuilder.RenameColumn(
                name: "imageUrl",
                table: "SkinAnalysis",
                newName: "ImageUrl");

            migrationBuilder.RenameIndex(
                name: "IX_SkinAnalysis_userId",
                table: "SkinAnalysis",
                newName: "IX_SkinAnalysis_UserId");

            migrationBuilder.RenameColumn(
                name: "confidence",
                table: "Detection",
                newName: "Confidence");

            migrationBuilder.RenameColumn(
                name: "className",
                table: "Detection",
                newName: "ClassName");

            migrationBuilder.RenameColumn(
                name: "bbox",
                table: "Detection",
                newName: "Bbox");

            migrationBuilder.RenameColumn(
                name: "userId",
                table: "CosmeticUsage",
                newName: "UserId");

            migrationBuilder.RenameColumn(
                name: "startDate",
                table: "CosmeticUsage",
                newName: "StartDate");

            migrationBuilder.RenameColumn(
                name: "productName",
                table: "CosmeticUsage",
                newName: "ProductName");

            migrationBuilder.RenameColumn(
                name: "notes",
                table: "CosmeticUsage",
                newName: "Notes");

            migrationBuilder.RenameColumn(
                name: "frequency",
                table: "CosmeticUsage",
                newName: "Frequency");

            migrationBuilder.RenameColumn(
                name: "endDate",
                table: "CosmeticUsage",
                newName: "EndDate");

            migrationBuilder.RenameColumn(
                name: "category",
                table: "CosmeticUsage",
                newName: "Category");

            migrationBuilder.RenameIndex(
                name: "IX_CosmeticUsage_userId",
                table: "CosmeticUsage",
                newName: "IX_CosmeticUsage_UserId");

            migrationBuilder.RenameColumn(
                name: "skinAnalysisId",
                table: "AnalysisResult",
                newName: "SkinAnalysisId");

            migrationBuilder.RenameColumn(
                name: "outputImageUrl",
                table: "AnalysisResult",
                newName: "OutputImageUrl");

            migrationBuilder.RenameColumn(
                name: "acneScore",
                table: "AnalysisResult",
                newName: "AcneScore");

            migrationBuilder.RenameColumn(
                name: "acneCount",
                table: "AnalysisResult",
                newName: "AcneCount");

            migrationBuilder.RenameColumn(
                name: "tta_applied",
                table: "AnalysisResult",
                newName: "TtaApplied");

            migrationBuilder.RenameIndex(
                name: "IX_AnalysisResult_skinAnalysisId",
                table: "AnalysisResult",
                newName: "IX_AnalysisResult_SkinAnalysisId");

            migrationBuilder.AddForeignKey(
                name: "FK_AnalysisResult_SkinAnalysis_SkinAnalysisId",
                table: "AnalysisResult",
                column: "SkinAnalysisId",
                principalTable: "SkinAnalysis",
                principalColumn: "Id",
                onDelete: ReferentialAction.Cascade);

            migrationBuilder.AddForeignKey(
                name: "FK_CosmeticUsage_AspNetUsers_UserId",
                table: "CosmeticUsage",
                column: "UserId",
                principalTable: "AspNetUsers",
                principalColumn: "Id",
                onDelete: ReferentialAction.Restrict);

            migrationBuilder.AddForeignKey(
                name: "FK_SkinAnalysis_AspNetUsers_UserId",
                table: "SkinAnalysis",
                column: "UserId",
                principalTable: "AspNetUsers",
                principalColumn: "Id",
                onDelete: ReferentialAction.Restrict);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropForeignKey(
                name: "FK_AnalysisResult_SkinAnalysis_SkinAnalysisId",
                table: "AnalysisResult");

            migrationBuilder.DropForeignKey(
                name: "FK_CosmeticUsage_AspNetUsers_UserId",
                table: "CosmeticUsage");

            migrationBuilder.DropForeignKey(
                name: "FK_SkinAnalysis_AspNetUsers_UserId",
                table: "SkinAnalysis");

            migrationBuilder.RenameColumn(
                name: "UserId",
                table: "SkinAnalysis",
                newName: "userId");

            migrationBuilder.RenameColumn(
                name: "UploadDate",
                table: "SkinAnalysis",
                newName: "uploadDate");

            migrationBuilder.RenameColumn(
                name: "Notes",
                table: "SkinAnalysis",
                newName: "notes");

            migrationBuilder.RenameColumn(
                name: "ImageUrl",
                table: "SkinAnalysis",
                newName: "imageUrl");

            migrationBuilder.RenameIndex(
                name: "IX_SkinAnalysis_UserId",
                table: "SkinAnalysis",
                newName: "IX_SkinAnalysis_userId");

            migrationBuilder.RenameColumn(
                name: "Confidence",
                table: "Detection",
                newName: "confidence");

            migrationBuilder.RenameColumn(
                name: "ClassName",
                table: "Detection",
                newName: "className");

            migrationBuilder.RenameColumn(
                name: "Bbox",
                table: "Detection",
                newName: "bbox");

            migrationBuilder.RenameColumn(
                name: "UserId",
                table: "CosmeticUsage",
                newName: "userId");

            migrationBuilder.RenameColumn(
                name: "StartDate",
                table: "CosmeticUsage",
                newName: "startDate");

            migrationBuilder.RenameColumn(
                name: "ProductName",
                table: "CosmeticUsage",
                newName: "productName");

            migrationBuilder.RenameColumn(
                name: "Notes",
                table: "CosmeticUsage",
                newName: "notes");

            migrationBuilder.RenameColumn(
                name: "Frequency",
                table: "CosmeticUsage",
                newName: "frequency");

            migrationBuilder.RenameColumn(
                name: "EndDate",
                table: "CosmeticUsage",
                newName: "endDate");

            migrationBuilder.RenameColumn(
                name: "Category",
                table: "CosmeticUsage",
                newName: "category");

            migrationBuilder.RenameIndex(
                name: "IX_CosmeticUsage_UserId",
                table: "CosmeticUsage",
                newName: "IX_CosmeticUsage_userId");

            migrationBuilder.RenameColumn(
                name: "SkinAnalysisId",
                table: "AnalysisResult",
                newName: "skinAnalysisId");

            migrationBuilder.RenameColumn(
                name: "OutputImageUrl",
                table: "AnalysisResult",
                newName: "outputImageUrl");

            migrationBuilder.RenameColumn(
                name: "AcneScore",
                table: "AnalysisResult",
                newName: "acneScore");

            migrationBuilder.RenameColumn(
                name: "AcneCount",
                table: "AnalysisResult",
                newName: "acneCount");

            migrationBuilder.RenameColumn(
                name: "TtaApplied",
                table: "AnalysisResult",
                newName: "tta_applied");

            migrationBuilder.RenameIndex(
                name: "IX_AnalysisResult_SkinAnalysisId",
                table: "AnalysisResult",
                newName: "IX_AnalysisResult_skinAnalysisId");

            migrationBuilder.AddForeignKey(
                name: "FK_AnalysisResult_SkinAnalysis_skinAnalysisId",
                table: "AnalysisResult",
                column: "skinAnalysisId",
                principalTable: "SkinAnalysis",
                principalColumn: "Id",
                onDelete: ReferentialAction.Cascade);

            migrationBuilder.AddForeignKey(
                name: "FK_CosmeticUsage_AspNetUsers_userId",
                table: "CosmeticUsage",
                column: "userId",
                principalTable: "AspNetUsers",
                principalColumn: "Id",
                onDelete: ReferentialAction.Restrict);

            migrationBuilder.AddForeignKey(
                name: "FK_SkinAnalysis_AspNetUsers_userId",
                table: "SkinAnalysis",
                column: "userId",
                principalTable: "AspNetUsers",
                principalColumn: "Id",
                onDelete: ReferentialAction.Restrict);
        }
    }
}
