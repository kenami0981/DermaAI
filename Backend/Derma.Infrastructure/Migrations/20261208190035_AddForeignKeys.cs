using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Derma.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class AddForeignKeys : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.CreateIndex(
                name: "IX_SkinAnalysis_userId",
                table: "SkinAnalysis",
                column: "userId");

            migrationBuilder.AddForeignKey(
                name: "FK_SkinAnalysis_AspNetUsers_userId",
                table: "SkinAnalysis",
                column: "userId",
                principalTable: "AspNetUsers",
                principalColumn: "Id",
                onDelete: ReferentialAction.Restrict);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropForeignKey(
                name: "FK_SkinAnalysis_AspNetUsers_userId",
                table: "SkinAnalysis");

            migrationBuilder.DropIndex(
                name: "IX_SkinAnalysis_userId",
                table: "SkinAnalysis");
        }
    }
}
