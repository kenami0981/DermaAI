using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Derma.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class AddCosmeticUsageUserForeignKey2 : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.CreateIndex(
                name: "IX_CosmeticUsage_userId",
                table: "CosmeticUsage",
                column: "userId");

            migrationBuilder.AddForeignKey(
                name: "FK_CosmeticUsage_AspNetUsers_userId",
                table: "CosmeticUsage",
                column: "userId",
                principalTable: "AspNetUsers",
                principalColumn: "Id",
                onDelete: ReferentialAction.Restrict);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropForeignKey(
                name: "FK_CosmeticUsage_AspNetUsers_userId",
                table: "CosmeticUsage");

            migrationBuilder.DropIndex(
                name: "IX_CosmeticUsage_userId",
                table: "CosmeticUsage");
        }
    }
}
